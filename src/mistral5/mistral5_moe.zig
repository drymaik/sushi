//! Shortcut router and two-matrix expert bank. Projection weights use [out,in],
//! packed weights [expert,out,in/2], scales [expert,out,in/32].
const std = @import("std");
const api = @import("../tensor/api.zig");
const A = api.Arr;
const mlp = @import("mistral5_mlp.zig");
const mxfp4_nax = @import("mistral5_mxfp4_nax.zig");
const lossless = @import("mistral5_lossless_kernels.zig");
pub const max_experts: c_int = 512;
pub const max_top_k: u32 = 16;
pub const max_latent_dim: c_int = 2048;

pub const RouteOpts = struct {
    /// true for Nano (`keys = sigmoid(logits) + bias`), false for Flash (`keys = logits + bias`).
    bias_on_score: bool = true,
    routed_scale: f32 = 3.16,
    top_k: u32 = 10,
    clamp_scale: f32 = 16.0,
};

const msl = @import("msl.zig").moe;
pub const gate_source = msl.gate_source;
pub const gate_mma_source = msl.gate_mma_source;
pub const router_source = msl.router_source;
pub const expert_source = msl.expert_source;
pub const mix_source = msl.mix_source;
pub const specs = msl.specs;

pub const Bank = @import("mistral5_weights.zig").Bank;
pub const Weights = struct {
    gate: A,
    router_biases: A,
    down: A,
    bank: Bank,
    norm: A,
    up: A,
    shared: mlp.Weights,
};
pub const Result = struct { routed: A, shared: A };

pub fn router(logits: A, bias: A, opts: RouteOpts) ![2]A {
    const dims = api.getShape(logits);
    if (dims.len != 2 or dims[0] <= 0 or dims[1] <= 0 or dims[1] > max_experts or api.dtype(logits) != .float32) return error.TensorShape;
    const n_exp = dims[1];
    if (opts.top_k == 0 or opts.top_k > max_top_k or opts.top_k > @as(u32, @intCast(n_exp)) or !(opts.routed_scale > 0) or !std.math.isFinite(opts.routed_scale))
        return error.TensorShape;
    try mlp.check(bias, .float32, &.{n_exp});
    const topk: c_int = @intCast(opts.top_k);
    var cfg: api.KernelConfig = .{ .grid = .{ 32, dims[0], 1 }, .group = .{ 32, 1, 1 } };
    try cfg.addOutput(&.{ dims[0], topk }, .uint32);
    try cfg.addOutput(&.{ dims[0], topk }, .float32);
    try cfg.addTemplate("NUM_EXPERTS", .{ .int = n_exp });
    try cfg.addTemplate("TOPK", .{ .int = topk });
    try cfg.addTemplate("ROUTED_SCALE", .{ .int = @bitCast(opts.routed_scale) });
    try cfg.addTemplate("BIAS_ON_LOGITS", .{ .boolean = !opts.bias_on_score });
    return api.launch2(try mlp.kernel(specs[0]), &.{ logits, bias }, &cfg);
}

pub fn project(x: A, w: A, scales: A, ids: A, n_exp: c_int, topk: c_int, clamp_scale: f32, up: bool) !A {
    const t = api.getShape(ids)[0];
    const x_dims = api.getShape(x);
    const w_dims = api.getShape(w);
    if (x_dims.len != 2 or w_dims.len != 3 or w_dims[0] != n_exp) return error.TensorShape;
    const k = x_dims[1];
    const n = w_dims[1];
    if (k <= 0 or n <= 0 or @rem(k, 32) != 0) return error.TensorShape;
    try mlp.check(w, .uint8, &.{ n_exp, n, @divExact(k, 2) });
    try mlp.check(scales, .uint8, &.{ n_exp, n, @divExact(k, 32) });
    const tiles = t * topk;
    var cfg: api.KernelConfig = .{ .grid = .{ @divTrunc(n + 1, 2) * 32, tiles, 1 }, .group = .{ 32, 1, 1 } };
    try cfg.addTemplate("TOPK", .{ .int = topk });
    try cfg.addTemplate("CLAMP", .{ .int = @bitCast(clamp_scale) });
    try cfg.addTemplate("UP", .{ .boolean = up });
    try cfg.addOutput(&.{ t * topk, n }, .float32);
    return api.launch1(try mlp.kernel(specs[1]), &.{ x, w, scales, ids }, &cfg);
}

pub fn mixNorm(values: A, weights: A, norm: A, eps: f32, latent_dim: c_int, topk: c_int) !A {
    return mixNormRotated(values, weights, norm, eps, latent_dim, topk, false);
}

pub fn mixNormRotated(values: A, weights: A, norm: A, eps: f32, latent_dim: c_int, topk: c_int, rotate: bool) !A {
    if (rotate and (latent_dim <= 0 or latent_dim > max_latent_dim or @rem(latent_dim, 128) != 0)) return error.TensorShape;
    if (api.getShape(values)[1] != latent_dim) return error.TensorShape;
    const t = api.getShape(weights)[0];
    const epsilon = try api.newData(&eps, &.{1}, .float32);
    defer api.free(epsilon);
    var cfg: api.KernelConfig = .{ .grid = .{ 256, t, 1 }, .group = .{ 256, 1, 1 } };
    try cfg.addOutput(&.{ t, latent_dim }, .bfloat16);
    try cfg.addTemplate("ROTATE", .{ .boolean = rotate });
    try cfg.addTemplate("D", .{ .int = latent_dim });
    try cfg.addTemplate("TOPK", .{ .int = topk });
    return api.launch1(try mlp.kernel(specs[2]), &.{ values, weights, norm, epsilon }, &cfg);
}

pub fn routedLatent(latent: A, logits: A, bias: A, bank: Bank, norm: A, eps: f32, opts: RouteOpts) !A {
    return routedLatentRotated(latent, logits, bias, bank, norm, eps, opts, false);
}

pub fn routedLatentRotated(latent: A, logits: A, bias: A, bank: Bank, norm: A, eps: f32, opts: RouteOpts, rotate: bool) !A {
    const l_dims = api.getShape(latent);
    if (l_dims.len != 2 or l_dims[0] <= 0 or l_dims[1] <= 0 or l_dims[1] > max_latent_dim or @rem(l_dims[1], 32) != 0 or api.dtype(latent) != .bfloat16)
        return error.TensorShape;
    if (!(eps > 0) or !(opts.clamp_scale > 0) or !std.math.isFinite(opts.clamp_scale)) return error.TensorShape;
    const t = l_dims[0];
    const latent_dim = l_dims[1];
    const log_dims = api.getShape(logits);
    if (log_dims.len != 2 or log_dims[0] != t or log_dims[1] <= 0 or log_dims[1] > max_experts or api.dtype(logits) != .float32) return error.TensorShape;
    const n_exp = log_dims[1];
    try mlp.check(norm, .bfloat16, &.{latent_dim});
    const routes = try router(logits, bias, opts);
    defer api.free(routes[0]);
    defer api.free(routes[1]);
    const ids = routes[0];
    const topk: c_int = @intCast(opts.top_k);
    if (bank == .ragged and api.size(bank.ragged.expert_h) != n_exp) return error.TensorShape;
    const w1_dims = if (bank == .dense) api.getShape(bank.dense.w1) else &[_]c_int{};

    const use_nax = bank == .dense and mxfp4_nax.isAvailable(@intCast(t)) and
        @rem(latent_dim, 64) == 0 and
        w1_dims.len == 3 and w1_dims[1] > 0 and @rem(w1_dims[1], 64) == 0;
    const values = if (bank == .ragged)
        try lossless.forwardRaggedPairs(latent, ids, routes[1], bank.ragged, opts.clamp_scale)
    else if (use_nax)
        try mxfp4_nax.forwardRoutedNax(latent, ids, routes[1], bank.dense.w1, bank.dense.w1_scale, bank.dense.w2, bank.dense.w2_scale, opts.clamp_scale)
    else blk: {
        const x = try api.astype(latent, .float32);
        defer api.free(x);
        const hidden = try project(x, bank.dense.w1, bank.dense.w1_scale, ids, n_exp, topk, opts.clamp_scale, true);
        defer api.free(hidden);
        break :blk try project(hidden, bank.dense.w2, bank.dense.w2_scale, ids, n_exp, topk, opts.clamp_scale, false);
    };
    defer api.free(values);
    return mixNormRotated(values, routes[1], norm, eps, latent_dim, if (use_nax) 0 else topk, rotate);
}

fn gateConfig(e: c_int, t: c_int) api.KernelConfig {
    const cols: c_int = if (t >= 16) 32 else 1;
    const rows: c_int = if (t >= 16) 16 else 4;
    return .{ .grid = .{ (@divTrunc(e - 1, cols) + 1) * 128, @divTrunc(t - 1, rows) + 1, 1 }, .group = .{ 128, 1, 1 } };
}

pub fn gateLogits(shortcut: A, gate: A) !A {
    const dims = api.getShape(gate);
    if (dims.len != 2 or dims[0] <= 0 or dims[0] > max_experts or dims[1] <= 0 or @rem(dims[1], 4) != 0 or api.dtype(gate) != .bfloat16) return error.TensorShape;
    const t = try mlp.rows(shortcut, dims[1]);
    var cfg = gateConfig(dims[0], t);
    try cfg.addOutput(&.{ t, dims[0] }, .float32);
    const kernel = if (t < 16) try mlp.kernel(specs[3]) else try mlp.kernel(specs[4]);
    return api.launch1(kernel, &.{ shortcut, gate }, &cfg);
}

pub fn forward(shortcut: A, ffn: A, w: Weights, eps: f32, opts: RouteOpts) !Result {
    const s_dims = api.getShape(shortcut);
    if (s_dims.len != 2 or s_dims[0] <= 0 or s_dims[1] <= 0 or api.dtype(shortcut) != .bfloat16) return error.TensorShape;
    try mlp.check(ffn, .bfloat16, s_dims);
    const logits = try gateLogits(shortcut, w.gate);
    defer api.free(logits);
    const latent = try mlp.linear(shortcut, w.down);
    defer api.free(latent);
    const y = try routedLatent(latent, logits, w.router_biases, w.bank, w.norm, eps, opts);
    defer api.free(y);
    const routed = try mlp.linear(y, w.up);
    errdefer api.free(routed);
    return .{ .routed = routed, .shared = try mlp.forward(ffn, w.shared) };
}

pub const Routes = struct { ids: [10]u32, weights: [10]f32 };
pub fn routeRef(logits: *const [512]f32, bias: *const [512]f32) Routes {
    return routeRefOpts(logits, bias, .{});
}

pub fn routeRefOpts(logits: *const [512]f32, bias: *const [512]f32, opts: RouteOpts) Routes {
    var scores: [512]f32 = undefined;
    var keys: [512]f32 = undefined;
    for (logits, bias, 0..) |x, b, i| {
        scores[i] = 1 / (1 + @exp(-x));
        const key = (if (opts.bias_on_score) scores[i] else x) + b;
        keys[i] = if (std.math.isNan(key)) std.math.inf(f32) else key;
    }
    var used: [512]bool = @splat(false);
    var r: Routes = undefined;
    var sum: f32 = 0;
    for (&r.ids, &r.weights) |*id, *w| {
        var best: usize = 512;
        for (0..512) |i| if (!used[i] and (best == 512 or keys[i] > keys[best])) {
            best = i;
        };
        id.* = @intCast(best);
        used[best] = true;
        w.* = scores[best];
        sum += w.*;
    }
    for (&r.weights) |*v| v.* = v.* / sum * opts.routed_scale;
    return r;
}

pub fn dotRef(x: []const f32, w: []const u8, scales: []const u8) f32 {
    const lut = [_]f32{ 0, 0.5, 1, 1.5, 2, 3, 4, 6 };
    std.debug.assert(x.len == w.len * 2 and x.len == scales.len * 32);
    var acc: f32 = 0;
    for (x, 0..) |v, i| {
        const nibble = w[i / 2] >> @as(u3, @intCast((i % 2) * 4));
        const code = scales[i / 32];
        const scale: f32 = if (code == 0) 0x1p-127 else @bitCast(@as(u32, code) << 23);
        acc += mlp.bf(v) * lut[nibble & 7] * (if (nibble & 8 != 0) -scale else scale);
    }
    return acc;
}

pub const RefBank = struct { w1: []const u8, s1: []const u8, w2: []const u8, s2: []const u8 };
fn rowRef(x: []const f32, w: []const u8, s: []const u8, row: usize) f32 {
    const bytes = x.len / 2;
    const blocks = x.len / 32;
    return dotRef(x, w[row * bytes ..][0..bytes], s[row * blocks ..][0..blocks]);
}

/// One token, with caller-provided scratch so small synthetic banks can be tested.
pub fn routedRef(x: []const f32, bank: RefBank, r: Routes, norm: []const f32, eps: f32, hidden: []f32, out: []f32) void {
    @memset(out, 0);
    for (r.ids, r.weights) |id, weight| {
        for (hidden, 0..) |*h, j| h.* = mlp.activationRef(rowRef(x, bank.w1, bank.s1, id * hidden.len + j), true);
        for (out, 0..) |*y, j| y.* += weight * rowRef(hidden, bank.w2, bank.s2, id * out.len + j);
    }
    var ss: f32 = 0;
    for (out) |*y| {
        y.* = mlp.bf(y.*);
        ss += y.* * y.*;
    }
    const inv = 1 / @sqrt(ss / @as(f32, @floatFromInt(out.len)) + eps);
    for (out, norm) |*y, g| y.* = mlp.bf(mlp.bf(y.* * inv) * mlp.bf(g));
}

pub const RefWeights = struct {
    expert_width: usize = 4096,
    route_opts: RouteOpts = .{},
    gate: []const f32,
    bias: *const [512]f32,
    down: []const f32,
    up: []const f32,
    norm: []const f32,
    bank: RefBank,
    shared_w1: []const f32,
    shared_w2: []const f32,
};

/// Single-token reference for the shortcut, with independent shared input.
pub fn forwardRef(shortcut: []const f32, ffn: []const f32, w: RefWeights, eps: f32, routed: []f32, shared: []f32) void {
    var logits: [512]f32 = @splat(0);
    for (&logits, 0..) |*logit, e| {
        const row = w.gate[e * shortcut.len ..][0..shortcut.len];
        for (shortcut, row) |x, g| logit.* += mlp.bf(x) * g;
    }
    var latent: [max_latent_dim]f32 = undefined;
    var mixed: [max_latent_dim]f32 = undefined;
    var hidden: [8192]f32 = undefined;
    const d = w.norm.len;
    const n = w.expert_width;
    mlp.linearRef(shortcut, w.down, latent[0..d]);
    routedRef(latent[0..d], w.bank, routeRefOpts(&logits, w.bias, w.route_opts), w.norm, eps, hidden[0..n], mixed[0..d]);
    mlp.linearRef(mixed[0..d], w.up, routed);
    mlp.denseRef(ffn, w.shared_w1, w.shared_w2, hidden[0..@divExact(w.shared_w1.len, ffn.len)], shared);
}

test "mistral5 score bias and logit bias select cleanly while weighting by raw sigmoid" {
    var logits: [512]f32 = @splat(0);
    var bias: [512]f32 = @splat(0);
    logits[511] = -@log(@as(f32, 3));
    bias[511] = 0.3;
    const r = routeRef(&logits, &bias);
    try std.testing.expectEqual(511, r.ids[0]);
    try std.testing.expectEqual(8, r.ids[9]);
    try std.testing.expectApproxEqAbs(@as(f32, 3.16 / 19.0), r.weights[0], 1e-6);

    // Flash logit-space routing: logits[511] = -ln(3) ≈ -1.0986, so +0.3 bias does NOT beat 0.0,
    // while +1.5 bias DOES beat 0.0; weight still uses raw sigmoid(logits[511]) = 0.25!
    const r_logit_miss = routeRefOpts(&logits, &bias, .{ .bias_on_score = false });
    try std.testing.expectEqual(0, r_logit_miss.ids[0]);
    try std.testing.expectEqual(9, r_logit_miss.ids[9]);
    bias[511] = 1.5;
    const r_logit_hit = routeRefOpts(&logits, &bias, .{ .bias_on_score = false });
    try std.testing.expectEqual(511, r_logit_hit.ids[0]);
    try std.testing.expectEqual(8, r_logit_hit.ids[9]);
    try std.testing.expectApproxEqAbs(@as(f32, 3.16 / 19.0), r_logit_hit.weights[0], 1e-6);
}
test "mistral5 routed BF16 barrier and MXFP4 pair order across blocks" {
    try std.testing.expectEqual(@as(f32, 1), mlp.activationRef(1, true));
    var w: [32]u8 = @splat(0);
    w[0] = 0xf1;
    w[16] = 0x42;
    var x: [64]f32 = @splat(1);
    x[0] = 2;
    try std.testing.expectEqual(@as(f32, 1), dotRef(&x, &w, &.{ 127, 128 }));
}
test "mistral5 two matrix routing normalizes after weighted sum" {
    const x: [32]f32 = @splat(1);
    const w1: [32 * 16]u8 = @splat(0x11);
    var w2: [32 * 16]u8 = @splat(0);
    w2[0] = 0x02;
    const scales: [32]u8 = @splat(127);
    const bank = RefBank{ .w1 = &w1, .s1 = &scales, .w2 = &w2, .s2 = &scales };
    var tmp: [32]f32 = undefined;
    var out: [32]f32 = undefined;
    const routes = Routes{ .ids = @splat(0), .weights = @splat(0.316) };
    routedRef(&x, bank, routes, &x, 1e-5, &tmp, &out);
    try std.testing.expectEqual(@as(f32, 5.65625), out[0]);
    try std.testing.expectEqual(@as(f32, 0), out[1]);
}

test "mistral5 router excludes already picked lanes even with negative infinite keys" {
    const logits: [512]f32 = @splat(0);
    const biases: [512]f32 = @splat(-std.math.inf(f32));
    const r = routeRef(&logits, &biases);
    try std.testing.expectEqual(9, r.ids[9]);
}

test "mistral5 shortcut and shared paths consume distinct inputs" {
    const down: [32]f32 = @splat(1);
    const up: [32]f32 = @splat(1);
    const gate: [512]f32 = @splat(0);
    const w1: [10 * 32 * 16]u8 = @splat(0x11);
    var w2: [10 * 32 * 16]u8 = @splat(0);
    for (0..10) |i| w2[i * 32 * 16] = 0x02;
    const scales: [10 * 32]u8 = @splat(127);
    var routed: [1]f32 = undefined;
    var shared: [1]f32 = undefined;
    forwardRef(&.{1}, &.{-1}, .{
        .expert_width = 32,
        .down = &down,
        .up = &up,
        .gate = &gate,
        .bias = &gate,
        .norm = &down,
        .bank = .{ .w1 = &w1, .s1 = &scales, .w2 = &w2, .s2 = &scales },
        .shared_w1 = &.{-1},
        .shared_w2 = &.{2},
    }, 1e-5, &routed, &shared);
    try std.testing.expectEqual(@as(f32, 5.65625), routed[0]);
    try std.testing.expectEqual(@as(f32, 1.9921875), shared[0]);
}

test "mistral5 SIMD router ties across lanes and repeated winners in one lane" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();
    const logits: [512]f32 = @splat(0);
    var bias: [512]f32 = @splat(-std.math.inf(f32));
    for ([_]usize{ 511, 479, 63, 31, 32, 128 }) |i| bias[i] = 1;
    const x = try api.newData(&logits, &.{ 1, 512 }, .float32);
    defer api.free(x);
    const b = try api.newData(&bias, &.{512}, .float32);
    defer api.free(b);
    const got = try router(x, b, .{});
    defer for (got) |a| api.free(a);
    const want = routeRef(&logits, &bias);
    try std.testing.expectEqualSlices(u32, &want.ids, try api.data(u32, got[0]));
    for (want.weights, try api.data(f32, got[1])) |v, actual| try std.testing.expectApproxEqAbs(v, actual, 1e-7);
}

test "mistral5 SIMD MXFP4 verify preserves nibble order block scales and tail" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();
    const k = 288;
    var x: [3 * k]f32 = undefined;
    var w: [2 * 3 * k / 2]u8 = undefined;
    var s: [2 * 3 * k / 32]u8 = undefined;
    for (&x, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 13)) - 6;
    for (&w, 0..) |*v, i| v.* = @truncate(i * 73 + 19);
    for (&s, 0..) |*v, i| v.* = @intCast(124 + i % 7);
    const ids = [_]u32{ 1, 0, 1 };
    const a = try api.newData(&x, &.{ 3, k }, .float32);
    defer api.free(a);
    const b = try api.newData(&w, &.{ 2, 3, k / 2 }, .uint8);
    defer api.free(b);
    const scales = try api.newData(&s, &.{ 2, 3, k / 32 }, .uint8);
    defer api.free(scales);
    const routes = try api.newData(&ids, &.{ 3, 1 }, .uint32);
    defer api.free(routes);
    const y = try project(a, b, scales, routes, 2, 1, 16, false);
    defer api.free(y);
    for (try api.data(f32, y), 0..) |v, i| {
        const t = i / 3;
        try std.testing.expectEqual(rowRef(x[t * k ..][0..k], &w, &s, ids[t] * 3 + i % 3), v);
    }
}

test "mistral5 gate tiles cover partial expert and token groups" {
    const decode = gateConfig(511, 15);
    try std.testing.expectEqual(128, decode.group[0]);
    try std.testing.expectEqual(511 * 128, decode.grid[0]);
    try std.testing.expectEqual(4, decode.grid[1]);
    const prefill = gateConfig(33, 17);
    try std.testing.expectEqual(128, prefill.group[0]);
    try std.testing.expectEqual(256, prefill.grid[0]);
    try std.testing.expectEqual(2, prefill.grid[1]);
}

test "mistral5 gate logits match FP32 and ordered Flash top ten" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();
    const k = 5632;
    const data = try std.testing.allocator.alloc(u16, (512 + 128) * k);
    defer std.testing.allocator.free(data);
    var rng = std.Random.DefaultPrng.init(54);
    for (data) |*v| {
        const x: f32 = @as(f32, @floatFromInt(rng.random().int(i8))) / 1024;
        v.* = @truncate(@as(u32, @bitCast(x)) >> 16);
    }
    const w = try api.newData(data.ptr, &.{ 512, k }, .bfloat16);
    defer api.free(w);
    const bias: [512]f32 = @splat(0);
    for ([_]usize{ 3, 16, 128 }) |t| {
        const rows = data[512 * k ..][0 .. t * k];
        const x = try api.newData(rows.ptr, &.{ @intCast(t), k }, .bfloat16);
        defer api.free(x);
        const y = try gateLogits(x, w);
        defer api.free(y);
        const got = try api.data(f32, y);
        for (0..t) |r| {
            var ref: [512]f32 = undefined;
            for (&ref, 0..) |*v, e| {
                var sum: f32 = 0;
                for (rows[r * k ..][0..k], data[e * k ..][0..k]) |a, b|
                    sum += @as(f32, @bitCast(@as(u32, a) << 16)) * @as(f32, @bitCast(@as(u32, b) << 16));
                v.* = sum;
                try std.testing.expect(@abs(sum - got[r * 512 + e]) < 1e-4);
            }
            const want = routeRefOpts(&ref, &bias, .{ .bias_on_score = false });
            const actual = routeRefOpts(got[r * 512 ..][0..512], &bias, .{ .bias_on_score = false });
            try std.testing.expectEqualSlices(u32, &want.ids, &actual.ids);
        }
    }
}

test "mistral5 Flash mix norm includes the partial second vector pass in RMS" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();

    const d = 1536;
    var rows: [2 * d]f32 = @splat(1);
    @memset(rows[d + 1024 ..], 5);
    const values = try api.newData(&rows, &.{ 2, d }, .float32);
    defer api.free(values);
    const weights = try api.newData(&[_]f32{ 0.75, 0.25 }, &.{ 1, 2 }, .float32);
    defer api.free(weights);
    const norm = try api.newData(&@as([d]u16, @splat(0x3f80)), &.{d}, .bfloat16);
    defer api.free(norm);
    // Mixed values are 1 and 2. Mean square 2 plus epsilon 2 gives inverse RMS 0.5.
    const out = try mixNorm(values, weights, norm, 2, d, 2);
    defer api.free(out);
    for (try api.data(u16, out), 0..) |bits, i|
        try std.testing.expectEqual(@as(u16, if (i < 1024) 0x3f00 else 0x3f80), bits);
}

test "mistral5 mix H128 matches standalone Fast8 on Nano and Flash" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();
    inline for (.{ 3, 7 }) |t| {
        inline for (.{ 768, 1536 }) |d| {
            var data: [t * 10 * d]f32 = undefined;
            for (&data, 0..) |*v, i| v.* = (@as(f32, @floatFromInt(i * 37 % 521)) - 260) / 31;
            const f = try api.newData(&data, &.{ t * 10, d }, .float32);
            defer api.free(f);
            const weights = try api.newData(&@as([t * 10]f32, @splat(0.1)), &.{ t, 10 }, .float32);
            defer api.free(weights);
            const norm = try api.newData(&@as([d]u16, @splat(0x3fa0)), &.{d}, .bfloat16);
            defer api.free(norm);
            for ([_]c_int{ 0, 10 }) |k| {
                const mix_values = if (k == 0) try api.newData(data[0 .. t * d], &.{ t, d }, .float32) else f;
                defer if (k == 0) api.free(mix_values);
                const plain = try mixNorm(mix_values, weights, norm, 1e-5, d, k);
                defer api.free(plain);
                const fused = try mixNormRotated(mix_values, weights, norm, 1e-5, d, k, true);
                defer api.free(fused);
                try mlp.expectRotation(plain, fused);
            }
        }
    }
}
