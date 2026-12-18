//! Separate or packed BF16 projections. K, V and beta are head-major.
const std = @import("std");
const api = @import("../tensor/api.zig");

const Arr = api.Arr;
const mlp = @import("mistral5_mlp.zig");
const kernel = mlp.kernel;

pub const dk = 128;
pub const dv = 64;
pub const updates = 3;
pub const l2_eps: f32 = 1e-6;

pub const Geometry = struct {
    heads: u32,
    q_dim: u32,
    k_dim: u32,
    output_dim: u32,
    channels: u32,
    projected: u32,
    gate_dim: u32,

    pub fn init(n_heads: u32) Geometry {
        const q = n_heads * dk;
        const k = updates * q;
        const o = n_heads * dv;
        const ch = q + k + updates * o;
        return .{
            .heads = n_heads,
            .q_dim = q,
            .k_dim = k,
            .output_dim = o,
            .channels = ch,
            .projected = ch + o,
            .gate_dim = n_heads * (1 + updates),
        };
    }
};

// Default Nano geometry kept for unit tests and reference helpers.
pub const nano = Geometry.init(24);
pub const flash = Geometry.init(40);
pub const heads = nano.heads;
pub const q_dim = nano.q_dim;
pub const k_dim = nano.k_dim;
pub const output_dim = nano.output_dim;
pub const channels = nano.channels;
pub const projected = nano.projected;
pub const gate_dim = nano.gate_dim;

pub const Options = struct {
    eps: f32 = 1e-5,
    lower_bound: ?f32 = null,
    // The checkpoint's Mamba2 RMSNormGated sets norm_before_gate=False.
    norm_before_gate: bool = false,
};

fn sigmoid(x: f32) f32 {
    return 1 / (1 + @exp(-x));
}
fn silu(x: f32) f32 {
    return x * sigmoid(x);
}

pub fn logDecay(decay: f32, a_log: f32, bias: f32, floor: ?f32) f32 {
    const x = decay + bias;
    const softplus = if (x > 20) x else @log(1 + @exp(x));
    const g = -@exp(a_log) * softplus;
    return if (floor) |f| @max(f, g) else g;
}

pub fn convCpu(history: *[3]f32, x: f32, w: [4]f32) f32 {
    var y: f32 = 0;
    for (history, w[0..3]) |h, c| y = @mulAdd(f32, h, c, y);
    history.* = .{ history[1], history[2], x };
    return silu(@mulAdd(f32, x, w[3], y));
}

pub fn normalize(x: *[dk]f32, scale: f32) void {
    var sum: f32 = 0;
    for (x) |v| sum += v * v;
    const r = scale / @sqrt(sum + l2_eps);
    for (x) |*v| v.* *= r;
}

/// One head, normalized Q (including 1/sqrt(dk)) and K, exponentiated decay, sigmoid beta.
pub fn stepCpu(state: *[dv][dk]f32, q: *const [dk]f32, k: *const [updates][dk]f32, v: *const [updates][dv]f32, decay: f32, beta: [updates]f32) [dv]f32 {
    var y: [dv]f32 = @splat(0);
    for (state, 0..) |*row, i| {
        for (row) |*x| x.* *= decay;
        for (k, v, beta) |*key, *value, b| {
            var p: f32 = 0;
            for (row, key) |x, w| p += x * w;
            const delta = b * (value[i] - p);
            for (row, key) |*x, w| x.* += delta * w;
        }
        for (row, q) |x, w| y[i] += x * w;
    }
    return y;
}

pub fn gateCpu(y: *[dv]f32, gate: *const [dv]f32, weight: *const [dv]f32, opts: Options) void {
    var ss: f32 = 0;
    for (y, gate) |*x, g| {
        if (!opts.norm_before_gate) x.* *= silu(g);
        ss += x.* * x.*;
    }
    const inv = 1 / @sqrt(ss / dv + opts.eps);
    for (y, gate, weight) |*x, g, w| {
        x.* = x.* * inv * w;
        if (opts.norm_before_gate) x.* *= silu(g);
    }
}

/// FP32 oracle for one packed projected row of any head count.
pub fn rowCpuFor(
    comptime n_heads: u32,
    state: *[n_heads][dv][dk]f32,
    history: *[3][Geometry.init(n_heads).channels]f32,
    x: *const [Geometry.init(n_heads).projected]f32,
    gates: *const [Geometry.init(n_heads).gate_dim]f32,
    conv: *const [Geometry.init(n_heads).channels][4]f32,
    a: [n_heads]f32,
    bias: [n_heads]f32,
    weight: *const [Geometry.init(n_heads).output_dim]f32,
    opts: Options,
    out: *[Geometry.init(n_heads).output_dim]f32,
) void {
    const geom = comptime Geometry.init(n_heads);
    var z: [geom.channels]f32 = undefined;
    for (&z, conv, 0..) |*r, w, c| {
        var h = [3]f32{ history[0][c], history[1][c], history[2][c] };
        r.* = convCpu(&h, x[c], w);
        for (h, 0..) |val, i| history[i][c] = val;
    }
    for (0..n_heads) |i| {
        const q = z[i * dk ..][0..dk];
        normalize(q, 1.0 / @sqrt(128.0));
        var k: [updates][dk]f32 = undefined;
        var v: [updates][dv]f32 = undefined;
        var b: [updates]f32 = undefined;
        for (0..updates) |h| {
            const j = i * updates + h;
            k[h] = z[geom.q_dim + j * dk ..][0..dk].*;
            normalize(&k[h], 1);
            v[h] = z[geom.q_dim + geom.k_dim + j * dv ..][0..dv].*;
            b[h] = sigmoid(gates[n_heads + j]);
        }
        const d = @exp(logDecay(gates[i], a[i], bias[i], opts.lower_bound));
        var y = stepCpu(&state[i], q, &k, &v, d, b);
        gateCpu(&y, x[geom.channels + i * dv ..][0..dv], weight[i * dv ..][0..dv], opts);
        out[i * dv ..][0..dv].* = y;
    }
}

/// FP32 oracle for one Nano-geometry packed projected row.
pub fn rowCpu(state: *[heads][dv][dk]f32, history: *[3][channels]f32, x: *const [projected]f32, gates: *const [gate_dim]f32, conv: *const [channels][4]f32, a: [heads]f32, bias: [heads]f32, weight: *const [output_dim]f32, opts: Options, out: *[output_dim]f32) void {
    rowCpuFor(heads, state, history, x, gates, conv, a, bias, weight, opts, out);
}

// Each SIMD group owns 128 contiguous channels, exactly one Q/K vector or two V vectors.
const msl = @import("msl.zig").gdp;
pub const conv_source = msl.conv_source;
pub const step_source = msl.step_source;
pub const gate_source = msl.gate_source;
pub const specs = msl.specs;

pub const Cache = struct {
    state: Arr = api.none,
    hist: Arr = api.none,
    cold: bool = false,

    pub fn deinit(self: *Cache) void {
        if (self.state.ctx != null) api.free(self.state);
        if (self.hist.ctx != null) api.free(self.hist);
        self.* = .{};
    }
};

pub const Params = struct { conv: Arr, a_log: Arr, dt_bias: Arr, o_norm: Arr };
pub const Weights = struct { wq: Arr, wk: Arr, wv: Arr, wo_gate: Arr, w_decay: Arr, w_beta: Arr, params: Params, wo: Arr };

fn fresh(shape: []const c_int) !Arr {
    return api.core_mod.handle(try api.core_mod.fresh(.float32, shape));
}

/// Each BF16 projection must have contiguous rows.
/// Derives head count dynamically from `cache.state` (24 for Nano, 40 for Flash).
/// On a failed launch discard the slot or restore its snapshot.
pub fn applySeparate(cache: *Cache, q: Arr, k: Arr, v: Arr, wo_gate: Arr, decay: Arr, beta: Arr, p: Params, opts: Options) !Arr {
    return apply(cache, false, q, k, v, wo_gate, decay, beta, p, opts, false);
}

pub fn applyPacked(cache: *Cache, packed_in: Arr, p: Params, opts: Options) !Arr {
    return apply(cache, true, packed_in, packed_in, packed_in, packed_in, packed_in, packed_in, p, opts, true);
}

fn apply(cache: *Cache, is_packed: bool, q: Arr, k: Arr, v: Arr, wo_gate: Arr, decay: Arr, beta: Arr, p: Params, opts: Options, comptime fuse: bool) !Arr {
    const state_shape = api.getShape(cache.state);
    if (api.dtype(cache.state) != .float32 or state_shape.len != 3 or state_shape[0] <= 0 or state_shape[0] > 128 or state_shape[1] != dv or state_shape[2] != dk) return error.TensorShape;
    const n_heads: c_int = state_shape[0];
    const g = Geometry.init(@intCast(n_heads));
    const ch: c_int = @intCast(g.channels);
    const out_dim: c_int = @intCast(g.output_dim);
    const rows = try mlp.rows(q, @intCast(if (is_packed) g.projected + g.gate_dim else g.q_dim));
    if (rows > @divTrunc(@as(c_int, std.math.maxInt(c_int)), @divExact(out_dim, 2)) or !(opts.eps > 0)) return error.TensorShape;
    if (!is_packed) {
        try mlp.check(k, .bfloat16, &.{ rows, @intCast(g.k_dim) });
        try mlp.check(v, .bfloat16, &.{ rows, updates * out_dim });
        try mlp.check(wo_gate, .bfloat16, &.{ rows, out_dim });
        try mlp.check(decay, .bfloat16, &.{ rows, n_heads });
        try mlp.check(beta, .bfloat16, &.{ rows, updates * n_heads });
    }
    try mlp.check(p.conv, .bfloat16, &.{ ch, 4 });
    try mlp.check(p.a_log, .float32, &.{n_heads});
    try mlp.check(p.dt_bias, .float32, &.{n_heads});
    try mlp.check(p.o_norm, .bfloat16, &.{out_dim});
    try mlp.check(cache.hist, .float32, &.{ 3, ch });
    const y = try fresh(&.{ rows, out_dim });
    defer api.free(y);
    const prefill = @import("mistral5_gdp_prefill.zig");
    var step: api.KernelConfig = if (rows >= 16) prefill.launch(n_heads) else .{ .grid = .{ out_dim * 32, 1, 1 }, .group = .{ 128, 1, 1 } };
    try step.addOutput(&.{ n_heads, dv, dk }, .float32);
    try step.addOutput(&.{ rows, out_dim }, .float32);
    try step.addTemplate("HEADS", .{ .int = n_heads });
    try step.addTemplate("COLD", .{ .boolean = cache.cold });
    try step.addTemplate("BOUNDED", .{ .boolean = opts.lower_bound != null });
    try step.addTemplate("LOWER", .{ .int = @bitCast(opts.lower_bound orelse @as(f32, 0)) });

    if (fuse and is_packed and rows == 1) {
        const next = try fresh(&.{ 3, ch });
        errdefer api.free(next);
        step.group = .{ 256, 1, 1 };
        try step.addOutput(&.{ 3, ch }, .float32);
        try api.launchInPlace(try kernel(specs[3]), &.{ q, p.conv, cache.hist, p.a_log, p.dt_bias }, &step, &.{ cache.state, y, next });
        api.free(cache.hist);
        cache.hist = next;
    } else {
        const z = try fresh(&.{ rows, ch });
        defer api.free(z);
        const conv_threads = @divExact(ch, 4);
        const conv_tg: c_int = if (@rem(conv_threads, 128) == 0) 128 else 32;
        var conv: api.KernelConfig = .{ .grid = .{ conv_threads, 1, 1 }, .group = .{ conv_tg, 1, 1 } };
        try conv.addOutput(&.{ 3, ch }, .float32);
        try conv.addOutput(&.{ rows, ch }, .float32);
        try conv.addTemplate("HEADS", .{ .int = n_heads });
        try conv.addTemplate("COLD", .{ .boolean = cache.cold });
        try conv.addTemplate("PACKED", .{ .boolean = is_packed });
        try api.launchInPlace(try kernel(specs[0]), &.{ q, k, v, p.conv }, &conv, &.{ cache.hist, z });

        try step.addTemplate("PACKED", .{ .boolean = is_packed });
        const step_k = if (rows >= 16) try kernel(prefill.specs[0]) else try kernel(specs[1]);
        try api.launchInPlace(step_k, &.{ z, decay, beta, p.a_log, p.dt_bias }, &step, &.{ cache.state, y });
    }
    cache.cold = false;
    return applyGate(y, wo_gate, p.o_norm, rows, n_heads, is_packed, opts);
}

pub fn applyGate(y: Arr, wo_gate: Arr, weight: Arr, rows: c_int, n_heads: c_int, is_packed: bool, opts: Options) !Arr {
    const out_dim = n_heads * dv;
    var gate: api.KernelConfig = .{ .grid = .{ @divExact(out_dim, 2), rows, 1 }, .group = .{ 32, 1, 1 } };
    try gate.addOutput(&.{ rows, out_dim }, .bfloat16);
    try gate.addTemplate("HEADS", .{ .int = n_heads });
    try gate.addTemplate("BEFORE", .{ .boolean = opts.norm_before_gate });
    try gate.addTemplate("EPS", .{ .int = @bitCast(opts.eps) });
    try gate.addTemplate("PACKED", .{ .boolean = is_packed });
    return api.launch1(try kernel(specs[2]), &.{ y, wo_gate, weight }, &gate);
}

/// Dense BF16 projections, checkpoint weights [out,in].
pub fn forward(cache: *Cache, x: Arr, w: Weights, opts: Options) !Arr {
    const q = try mlp.linear(x, w.wq);
    defer api.free(q);
    const k = try mlp.linear(x, w.wk);
    defer api.free(k);
    const v = try mlp.linear(x, w.wv);
    defer api.free(v);
    const wo_gate = try mlp.linear(x, w.wo_gate);
    defer api.free(wo_gate);
    const decay = try mlp.linear(x, w.w_decay);
    defer api.free(decay);
    const beta = try mlp.linear(x, w.w_beta);
    defer api.free(beta);
    const y = try applySeparate(cache, q, k, v, wo_gate, decay, beta, w.params, opts);
    defer api.free(y);
    return mlp.linear(y, w.wo);
}

test "GDP fused head matches three expanded GDN steps across token boundaries" {
    var state: [dv][dk]f32 = @splat(@splat(0.125));
    var expanded = state;
    var q: [dk]f32 = undefined;
    var k: [3][dk]f32 = undefined;
    var v: [3][dv]f32 = undefined;
    const b = [3]f32{ 0.25, 0.5, 0.875 };
    for (0..2) |t| {
        for (&q, 0..) |*x, i| x.* = @floatFromInt((i + t) % 7);
        normalize(&q, 1.0 / @sqrt(128.0));
        for (0..3) |h| {
            for (&k[h], 0..) |*x, i| x.* = @floatFromInt((i + h + t) % 5);
            normalize(&k[h], 1);
            for (&v[h], 0..) |*x, i| x.* = @floatFromInt((i + h) % 9);
            for (&expanded, 0..) |*row, i| {
                if (h == 0) for (row) |*x| {
                    x.* *= 0.75;
                };
                var p: f32 = 0;
                for (row, k[h]) |x, w| p += x * w;
                for (row, k[h]) |*x, w| x.* += (v[h][i] - p) * b[h] * w;
            }
        }
        const y = stepCpu(&state, &q, &k, &v, 0.75, b);
        for (expanded, state, y) |row, actual, o| {
            var expected: f32 = 0;
            for (row, actual, q) |x, a, w| {
                try std.testing.expectApproxEqAbs(x, a, 1e-6);
                expected += x * w;
            }
            try std.testing.expectApproxEqAbs(expected, o, 1e-6);
        }
    }
}

test "GDP causal window stores raw channels and clamps log decay" {
    var hist = [3]f32{ 1, 2, 3 };
    try std.testing.expectApproxEqAbs(silu(30), convCpu(&hist, 4, .{ 1, 2, 3, 4 }), 1e-6);
    try std.testing.expectEqualSlices(f32, &.{ 2, 3, 4 }, &hist);
    try std.testing.expectEqual(@as(f32, -2), logDecay(21, 0, 1, -2));
    try std.testing.expectEqual(@as(f32, -20), logDecay(50, 0, 1, -20));
    try std.testing.expectApproxEqAbs(-@log(@as(f32, 2)), logDecay(1, 0, -1, null), 1e-6);
}

test "GDP packed row uses head-major values, unscaled sigmoid and per-head gate (Nano 24h & Flash 40h)" {
    const alloc = std.testing.allocator;
    inline for (.{ 24, 40 }) |nh| {
        const g = comptime Geometry.init(nh);
        const state = try alloc.create([nh][dv][dk]f32);
        defer alloc.destroy(state);
        @memset(std.mem.asBytes(state), 0);
        const hist = try alloc.create([3][g.channels]f32);
        defer alloc.destroy(hist);
        @memset(std.mem.asBytes(hist), 0);
        const x = try alloc.create([g.projected]f32);
        defer alloc.destroy(x);
        @memset(x, 0);
        const i = nh - 1;
        x[i * dk] = 1;
        x[g.q_dim + (i * 3 + 1) * dk] = 1;
        x[g.q_dim + g.k_dim + (i * 3 + 1) * dv] = 2;
        x[g.channels + i * dv] = 1;
        var out: [g.output_dim]f32 = undefined;
        const weights: [g.output_dim]f32 = @splat(1);
        const conv = try alloc.create([g.channels][4]f32);
        defer alloc.destroy(conv);
        @memset(conv, .{ 0, 0, 0, 1 });
        const gates: [g.gate_dim]f32 = @splat(0);
        rowCpuFor(nh, state, hist, x, &gates, conv, @splat(0), @splat(0), &weights, .{ .eps = 1, .lower_bound = if (nh == 40) -20.0 else null }, &out);
        const k = silu(1) / @sqrt(silu(1) * silu(1) + l2_eps);
        const value = silu(2) * 0.5 * k;
        const y = value * k / @sqrt(@as(f32, 128)) * silu(1);
        try std.testing.expectApproxEqAbs(value, state[i][0][0], 1e-6);
        try std.testing.expectApproxEqAbs(y / @sqrt(1 + y * y / dv), out[i * dv], 1e-6);
        for (out, 0..) |o, j| if (j != i * dv) try std.testing.expectEqual(@as(f32, 0), o);
    }
}

test "GDP optional normalize-before-gate scales the normalized value" {
    var y: [dv]f32 = @splat(2);
    const gate: [dv]f32 = @splat(-1);
    const weight: [dv]f32 = @splat(3);
    gateCpu(&y, &gate, &weight, .{ .eps = 0.25, .norm_before_gate = true });
    try std.testing.expectApproxEqAbs(6 * silu(-1) / @sqrt(@as(f32, 4.25)), y[0], 1e-6);
}

test "mistral5 FAST6 projection packed GDP matches separate decode and prefill" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();
    const g = comptime Geometry.init(2);
    const filter: [g.channels * 4]u16 = @splat(0x3e80);
    const norm: [g.output_dim]u16 = @splat(0x3f80);
    const conv = try api.newData(&filter, &.{ g.channels, 4 }, .bfloat16);
    defer api.free(conv);
    const weight = try api.newData(&norm, &.{g.output_dim}, .bfloat16);
    defer api.free(weight);
    const zero = try api.zeros(&.{2}, .float32);
    defer api.free(zero);
    const p = Params{ .conv = conv, .o_norm = weight, .a_log = zero, .dt_bias = zero };
    var cache = Cache{ .cold = true };
    defer cache.deinit();
    cache.hist = try fresh(&.{ 3, g.channels });
    cache.state = try fresh(&.{ 2, dv, dk });
    for ([_]c_int{ 2, 17 }) |t| {
        var parts: [6]Arr = @splat(api.none);
        defer for (parts) |a| if (a.ctx != null) api.free(a);
        var data: [17 * g.k_dim]u16 = undefined;
        for (&parts, [_]c_int{ g.q_dim, g.k_dim, 3 * g.output_dim, g.output_dim, 2, 6 }, 0..) |*a, width, i| {
            for (data[0..@intCast(t * width)], 0..) |*v, j| v.* = @intCast(0x3d00 + (i * 97 + j * 37) % 640);
            a.* = try api.newData(&data, &.{ t, width }, .bfloat16);
        }
        const joined = try api.concat(&parts, 1);
        defer api.free(joined);
        cache.cold = true;
        const separate = try applySeparate(&cache, parts[0], parts[1], parts[2], parts[3], parts[4], parts[5], p, .{});
        defer api.free(separate);
        cache.cold = true;
        const fused = try applyPacked(&cache, joined, p, .{});
        defer api.free(fused);
        try std.testing.expectEqualSlices(u16, try api.data(u16, separate), try api.data(u16, fused));
    }
}

test "mistral5 gdp packed single token matches split kernels" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();
    inline for (.{ 24, 40 }) |nh| {
        const g = comptime Geometry.init(nh);
        const opts = Options{ .lower_bound = if (nh == 40) -20 else null };
        var data: [g.channels * 4]u16 = undefined;
        for (&data, 0..) |*v, j| v.* = @intCast(0x3d00 + j * 37 % 480 + (j % 7 % 2) * 32768);
        const conv = try api.newData(&data, &.{ g.channels, 4 }, .bfloat16);
        defer api.free(conv);
        const norm = try api.newData(&data, &.{g.output_dim}, .bfloat16);
        defer api.free(norm);
        const zero = try api.zeros(&.{nh}, .float32);
        defer api.free(zero);
        const p = Params{ .conv = conv, .a_log = zero, .dt_bias = zero, .o_norm = norm };
        var slots: [2]Cache = @splat(.{ .cold = true });
        defer for (&slots) |*slot| slot.deinit();
        for (&slots) |*slot| {
            slot.state = try fresh(&.{ nh, dv, dk });
            slot.hist = try fresh(&.{ 3, g.channels });
        }
        // Fill and then shift all three taps with distinct tokens.
        for (0..4) |t| {
            const x = try api.newData(data[t * 17 ..].ptr, &.{ 1, nh * 772 }, .bfloat16);
            defer api.free(x);
            const ref = try apply(&slots[0], true, x, x, x, x, x, x, p, opts, false);
            defer api.free(ref);
            const got = try applyPacked(&slots[1], x, p, opts);
            defer api.free(got);
            try std.testing.expectEqualSlices(u16, try api.data(u16, ref), try api.data(u16, got));
            try std.testing.expectEqualSlices(f32, try api.data(f32, slots[0].hist), try api.data(f32, slots[1].hist));
            try std.testing.expectEqualSlices(f32, try api.data(f32, slots[0].state), try api.data(f32, slots[1].state));
        }
    }
}
