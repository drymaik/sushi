//! Draft-only H128 shortlist. Each strided bucket contributes one FAST8 rerank candidate.
//! The coarse2 metallib entry points consume one weight sign bit and two activation planes.
const std = @import("std");
const mlp = @import("mistral5_mlp.zig");
const api = @import("../tensor/api.zig");
const A = api.Arr;
pub const specs = @import("msl.zig").shortlist.specs;

pub const max_slots = 8;
const buckets = 1024;

// Limit collisions to two rows per bucket on small heads. Rerank uses four SIMD groups.
fn candidateCount(v: c_int) c_int {
    if (v > 4 * buckets) return buckets;
    return @max(buckets, 4 * @divTrunc(v + 7, 8));
}

pub const Pick = struct { id: u32, conf: f32 };

const Model = @import("mistral5_model.zig").Model;
const fast8 = @import("../fast8_dense.zig");
var full: ?bool = null;

// Model storage owns both allocations so a reloaded weight cannot hit a stale handle.
fn coarse(m: *Model, d: c_int, v: c_int) !?[2]A {
    const o = m.weights.output;
    const store = &m.storage;
    var buf: [64]u8 = undefined;
    const key = try std.fmt.bufPrint(&buf, "\x00draft.{x}.q", .{@intFromPtr(o.weight.ctx)});
    const scale_key = key[0 .. key.len - 2];
    if (store.get(key)) |q| return .{ q, store.get(scale_key) orelse return error.InvalidFast8Weight };
    const core = api.core_mod;
    // Scratch recorded in a plan cannot escape into persistent storage.
    if (core.planActive() or core.poolGate() != .open) return null;
    if (core.poolLimit()) |limit| {
        const bytes = @as(u64, @intCast(v)) * (@as(u64, @intCast(d)) / 8 + 2);
        if (bytes > limit -| (core.poolTotal() -| core.poolFree())) return null;
    }
    try store.map.ensureUnusedCapacity(2);
    const k = try store.allocator.dupe(u8, key);
    errdefer store.allocator.free(k);
    const sk = try store.allocator.dupe(u8, scale_key);
    errdefer store.allocator.free(sk);
    var cfg: api.KernelConfig = .{ .grid = .{ 32 * v, 1, 1 }, .group = .{ 32, 1, 1 } };
    try cfg.addOutput(&.{ v, @divExact(d, 32) }, .uint32);
    try cfg.addOutput(&.{v}, .float16);
    const pair = try api.launch2(try mlp.kernel(specs[0]), &.{ o.weight, o.scales }, &cfg);
    store.map.putAssumeCapacityNoClobber(k, pair[0]);
    store.map.putAssumeCapacityNoClobber(sk, pair[1]);
    return pair;
}

// Confidence is normalized over candidates only. Target verification still uses every row.
fn pick(scores: A, ids: ?A, vocab: u32) !Pick {
    var cfg: api.KernelConfig = .{ .grid = .{ 256, 1, 1 }, .group = .{ 256, 1, 1 } };
    try cfg.addOutput(&.{1}, .uint32);
    try cfg.addOutput(&.{1}, .float32);
    try cfg.addTemplate("MAPPED", .{ .boolean = ids != null });
    const dummy = if (ids == null) try api.newData(&@as(u32, 0), &.{1}, .uint32) else api.none;
    defer api.free(dummy);
    const result = try api.launch2(try mlp.kernel(specs[3]), &.{ scores, ids orelse dummy }, &cfg);
    defer api.free(result[0]);
    defer api.free(result[1]);
    try api.evalAll(&result);
    return .{ .id = (try api.hostResult(u32, result[0], vocab))[0], .conf = (try api.hostResult(f32, result[1], null))[0] };
}

pub fn pickDraft(m: *Model, h: A) !Pick {
    const o = m.weights.output;
    const v: c_int = @intCast(m.config.vocab_size);
    const d: c_int = @intCast(m.config.dim);
    if (try mlp.rows(h, d) != 1) return error.TensorShape;
    if (o.mode == .fast8 and v >= buckets and d <= 8192 and @mod(d, 128) == 0 and !@import("../io_util.zig").diagEnvOnCached(&full, "SUSHI_LMHEAD_FULL")) {
        if (try coarse(m, d, v)) |pair| {
            const x = try fast8.rotateA16Rows(m.s, h);
            defer api.free(x);
            const groups = candidateCount(v);
            var cfg: api.KernelConfig = .{ .grid = .{ 128 * groups, 1, 1 }, .group = .{ 128, 1, 1 } };
            try cfg.addOutput(&.{groups}, .uint32);
            const ids = try api.launch1(try mlp.kernel(specs[1]), &.{ x, pair[0], pair[1] }, &cfg);
            defer api.free(ids);
            var rerank: api.KernelConfig = .{ .grid = .{ 32 * groups, 1, 1 }, .group = .{ 128, 1, 1 } };
            try rerank.addOutput(&.{groups}, .float32);
            const scores = try api.launch1(try mlp.kernel(specs[2]), &.{ x, o.weight, o.scales, ids }, &rerank);
            defer api.free(scores);
            return pick(scores, ids, m.config.vocab_size);
        }
    }
    const logits = try m.lmHead(h);
    defer api.free(logits);
    const flat = try api.reshape(logits, &.{v});
    defer api.free(flat);
    return pick(flat, null, m.config.vocab_size);
}

fn coarseBatch(x: A, pair: [2]A, groups: c_int, n: c_int) !A {
    var cfg: api.KernelConfig = .{ .grid = .{ 128 * groups, 1, 1 }, .group = .{ 128, 1, 1 } };
    try cfg.addOutput(&.{ n, groups }, .uint32);
    try cfg.addTemplate("CAP", .{ .int = if (n <= 4) 4 else 8 });
    try cfg.addTemplate("WIDTH", .{ .int = if (api.getShape(x)[1] <= 5632) 44 else 64 });
    try cfg.addTemplate("ROWS", .{ .int = n });
    return api.launch1(try mlp.kernel(specs[4]), &.{ x, pair[0], pair[1] }, &cfg);
}

fn pickRows(scores: A, ids: ?A, vocab: u32, out: []Pick) !void {
    const n: c_int = @intCast(out.len);
    var cfg: api.KernelConfig = .{ .grid = .{ 256, n, 1 }, .group = .{ 256, 1, 1 } };
    try cfg.addOutput(&.{n}, .uint32);
    try cfg.addOutput(&.{n}, .float32);
    try cfg.addTemplate("MAPPED", .{ .boolean = ids != null });
    const dummy = if (ids == null) try api.newData(&@as(u32, 0), &.{1}, .uint32) else api.none;
    defer api.free(dummy);
    const result = try api.launch2(try mlp.kernel(specs[6]), &.{ scores, ids orelse dummy }, &cfg);
    defer api.free(result[0]);
    defer api.free(result[1]);
    try api.evalAll(&result);
    const tokens = try api.hostResult(u32, result[0], vocab);
    const conf = try api.hostResult(f32, result[1], null);
    for (out, tokens, conf) |*p, id, c| p.* = .{ .id = id, .conf = c };
}

pub fn pickDraftBatch(m: *Model, h: A, out: []Pick) !void {
    if (out.len == 1) {
        out[0] = try pickDraft(m, h);
        return;
    }
    const o = m.weights.output;
    const v: c_int = @intCast(m.config.vocab_size);
    const d: c_int = @intCast(m.config.dim);
    const n = try mlp.rows(h, d);
    if (n != out.len or n > max_slots) return error.TensorShape;
    if (o.mode == .fast8 and v >= buckets and d <= 8192 and @mod(d, 128) == 0 and !@import("../io_util.zig").diagEnvOnCached(&full, "SUSHI_LMHEAD_FULL")) {
        if (try coarse(m, d, v)) |pair| {
            const x = try fast8.rotateA16Rows(m.s, h);
            defer api.free(x);
            const groups = candidateCount(v);
            const ids = try coarseBatch(x, pair, groups, n);
            defer api.free(ids);
            var rerank: api.KernelConfig = .{ .grid = .{ 32 * groups, n, 1 }, .group = .{ 128, 1, 1 } };
            try rerank.addOutput(&.{ n, groups }, .float32);
            const scores = try api.launch1(try mlp.kernel(specs[5]), &.{ x, o.weight, o.scales, ids }, &rerank);
            defer api.free(scores);
            return pickRows(scores, ids, m.config.vocab_size, out);
        }
    }
    const logits = try m.lmHead(h);
    defer api.free(logits);
    return pickRows(logits, null, m.config.vocab_size, out);
}

fn pack(row: [32]f32) u32 {
    var bits: u32 = 0;
    for (row, 0..) |v, i| bits |= @as(u32, @intFromBool(v >= 0)) << @intCast(i);
    return bits;
}

fn referencePick(scores: []const f32, ids: []const u32) Pick {
    var best: usize = 0;
    for (scores, 0..) |v, i| if (v > scores[best] or (v == scores[best] and ids[i] < ids[best])) {
        best = i;
    };
    var sum: f32 = 0;
    for (scores) |v| sum += @exp(v - scores[best]);
    return .{ .id = ids[best], .conf = std.math.clamp(-@log(@max(sum - 1, 1e-6)), -12, 12) };
}

pub fn checkPacking() !void {
    var row: [32]f32 = undefined;
    for (&row, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 4)) - 2;
    try std.testing.expectEqual(@as(u32, 0xcccccccc), pack(row));
}

pub fn checkConfidence() !void {
    const p = referencePick(&.{ 1000, 999, 1000 }, &.{ 17, 2, 5 });
    try std.testing.expectEqual(5, p.id);
    try std.testing.expectApproxEqAbs(@as(f32, -@log(1 + @exp(-1.0))), p.conf, 1e-6);
    try std.testing.expectEqual(0, referencePick(&.{ 0, 0 }, &.{ 1, 2 }).conf);
    try std.testing.expectApproxEqAbs(@as(f32, 2.944439), referencePick(&.{ @log(19.0), 0 }, &.{ 1, 2 }).conf, 1e-5);
    try std.testing.expectEqual(12, referencePick(&.{-999}, &.{7}).conf);
}

pub fn checkRecall() !void {
    const Batch = @Vector(128, f32);
    var prng = std.Random.DefaultPrng.init(42);
    const rng = prng.random();
    const x = try std.testing.allocator.alloc(Batch, 3072);
    defer std.testing.allocator.free(x);
    for (x) |*vec| {
        var a: [128]f32 = undefined;
        for (&a) |*f| f.* = rng.floatNorm(f32);
        vec.* = a;
    }
    const quant = try std.testing.allocator.alloc(Batch, x.len);
    defer std.testing.allocator.free(quant);
    const zero: Batch = @splat(0);
    const one: Batch = @splat(1);
    var mean = zero;
    for (x) |vec| mean += @abs(vec);
    const threshold = mean * @as(Batch, @splat(0.7979 / 3072.0));
    for (x, quant) |vec, *q| {
        const mag = one + @select(f32, @abs(vec) >= threshold, one, zero);
        q.* = @select(f32, vec >= zero, mag, -mag);
    }
    const neg: Batch = @splat(-std.math.inf(f32));
    var peak = neg;
    var retained = neg;
    const groups: usize = comptime candidateCount(4096);
    for (0..groups) |_| {
        var best = neg;
        var exact = neg;
        for (0..4096 / groups) |_| {
            var w: [3072]f32 = undefined;
            var sum: f32 = 0;
            for (&w) |*f| {
                f.* = rng.floatNorm(f32);
                sum += @abs(f.*);
            }
            const scale = sum / 3072.0;
            var a: Batch = @splat(0);
            var b: Batch = @splat(0);
            for (w, 0..) |weight, k| {
                a = @mulAdd(Batch, x[k], @splat(weight), a);
                b += if (weight >= 0) quant[k] else -quant[k];
            }
            b *= @as(Batch, @splat(scale));
            peak = @max(peak, a);
            exact = @select(f32, b > best, a, exact);
            best = @max(best, b);
        }
        retained = @max(retained, exact);
    }
    var hits: usize = 0;
    inline for (0..128) |i| hits += @intFromBool(peak[i] == retained[i]);
    try std.testing.expect(hits * 100 > 99 * 128);
}

pub fn checkGpu() !void {
    try checkSpikedRecall();
    try checkBucketTail();
    for ([_]f32{ 0, @log(19.0), 100 }, [_]f32{ 0, 2.944439, 12 }) |gap, expected| {
        const scores = try api.newData(&[2]f32{ gap, 0 }, &.{2}, .float32);
        defer api.free(scores);
        try std.testing.expectApproxEqAbs(expected, (try pick(scores, null, 2)).conf, 1e-5);
    }
    const previous = full;
    defer full = previous;
    full = false;
    var m: Model = undefined;
    m.s = api.stream();
    m.storage = @import("../trunk.zig").Weights.init(std.testing.allocator);
    defer m.storage.deinit();
    var cfg: @import("mistral5_config.zig").Config = undefined;
    cfg.dim = 128;
    cfg.vocab_size = 2048;
    m.config = cfg;
    var h: [128]u16 = @splat(0);
    h[0] = 0x3f80;
    const x = try api.newData(&h, &.{ 1, 128 }, .bfloat16);
    defer api.free(x);
    const rotated = try @import("../fast8_dense.zig").rotateA16Rows(m.s, x);
    defer api.free(rotated);
    const data = try api.data(u16, rotated);
    const w = try std.testing.allocator.alloc(i8, 2048 * 128);
    defer std.testing.allocator.free(w);
    @memset(w, 0);
    for (data, 0..) |bits, i| w[1573 * 128 + i] = if (bits & 0x8000 == 0) 1 else -1;
    const scales: [2048]f16 = @splat(1);
    var weights: @import("mistral5_weights.zig").ModelWeights = undefined;
    weights.output = .{ .mode = .fast8, .weight = try api.newData(w.ptr, &.{ 2048, 128 }, .int8) };
    m.weights = weights;
    defer api.free(m.weights.output.weight);
    m.weights.output.scales = try api.newData(&scales, &.{ 1, 2048 }, .float16);
    defer api.free(m.weights.output.scales);
    const first = try pickDraft(&m, x);
    try std.testing.expectEqual(1573, first.id);
    const value: f32 = @bitCast(@as(u32, data[0] & 0x7fff) << 16);
    const tail = @exp(-128 * value);
    try std.testing.expectApproxEqAbs(@min(12, -@log((buckets - 1) * tail)), first.conf, 1e-4);
    try std.testing.expectEqual(first, try pickDraft(&m, x));
    try std.testing.expectEqual(2, m.storage.map.count());
    // Vary the logit gap below saturation across both halves of the largest tile.
    var batch_h: [8][128]u16 = @splat(@splat(0));
    for (&batch_h, 0..) |*row, i| row[0] = @as(u16, 0x3e00) + @as(u16, @intCast(i)) * 32;
    const many = try api.newData(&batch_h, &.{ 8, 128 }, .bfloat16);
    defer api.free(many);
    var picks: [8]Pick = undefined;
    try pickDraftBatch(&m, many, &picks);
    for (picks, 0..) |p, i| {
        const row = try @import("mistral5_model.zig").rows(many, i, i + 1);
        defer api.free(row);
        const solo = try pickDraft(&m, row);
        try std.testing.expectEqual(solo.id, p.id);
        try std.testing.expect(@abs(solo.conf - p.conf) < 1e-4);
    }
    const packed_rows = (try coarse(&m, 128, 2048)).?;
    try std.testing.expectEqual(2048 * 4, api.size(packed_rows[0]));
    const codes = try api.data(u32, packed_rows[0]);
    const means = try api.data(f16, packed_rows[1]);
    try std.testing.expectEqual(0, means[0]);
    try std.testing.expectEqual(1, means[1573]);
    try std.testing.expectEqual(std.math.maxInt(u32), codes[0]);
    for (0..4) |j| {
        var row: [32]f32 = undefined;
        for (&row, 0..) |*a, i| a.* = @floatFromInt(w[1573 * 128 + 32 * j + i]);
        try std.testing.expectEqual(pack(row), codes[1573 * 4 + j]);
    }

    full = true;
    const all = try pickDraft(&m, x);
    try std.testing.expectEqual(first.id, all.id);
    try std.testing.expectApproxEqAbs(@min(12, -@log(2047 * tail)), all.conf, 1e-4);

    full = false;
    const table = try api.zeros(&.{ 2048, 128 }, .bfloat16);
    defer api.free(table);
    const saved = m.weights.output;
    defer m.weights.output = saved;
    m.weights.output = .{ .weight = table };
    const tied = try pickDraft(&m, x);
    try std.testing.expectEqual(0, tied.id);
    try std.testing.expectApproxEqAbs(@as(f32, -@log(2047.0)), tied.conf, 1e-6);
}

fn checkSpikedRecall() !void {
    const d = 5632;
    const v = 32768;
    const trials = 100;
    try std.testing.expectEqual(1024, candidateCount(v));
    const alloc = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(42);
    const rng = prng.random();
    const h = try alloc.alloc(u16, trials * d);
    defer alloc.free(h);
    for (h) |*a| a.* = @intCast(@as(u32, @bitCast(rng.floatNorm(f32))) >> 16);
    const inputs = try api.newData(h.ptr, &.{ trials, d }, .bfloat16);
    defer api.free(inputs);
    var m: Model = undefined;
    m.s = api.stream();
    m.storage = @import("../trunk.zig").Weights.init(alloc);
    defer m.storage.deinit();
    m.config.dim = d;
    m.config.vocab_size = v;
    const rotated = try fast8.rotateA16Rows(m.s, inputs);
    defer api.free(rotated);
    const x = try api.data(u16, rotated);
    const w = try alloc.alloc(i8, v * d);
    defer alloc.free(w);
    for (w) |*a| a.* = @intFromFloat(@round(std.math.clamp(rng.floatNorm(f32) * 24, -127, 127)));
    // Add a correlated component to a different row for each query.
    for (0..trials) |i| {
        const id = (i * 7919 + 1573) % v;
        for (w[id * d ..][0..d], x[i * d ..][0..d]) |*a, bits| {
            const z: f32 = @bitCast(@as(u32, bits) << 16);
            a.* +|= @intFromFloat(@round(6 * z));
        }
    }
    const sc = try alloc.alloc(f16, v * (d / 128));
    defer alloc.free(sc);
    @memset(sc, 1.0 / 24.0);
    m.weights.output = .{ .mode = .fast8, .weight = try api.newData(w.ptr, &.{ v, d }, .int8) };
    defer api.free(m.weights.output.weight);
    m.weights.output.scales = try api.newData(sc.ptr, &.{ d / 128, v }, .float16);
    defer api.free(m.weights.output.scales);
    const previous = full;
    defer full = previous;
    full = false;
    var batch: [4]Pick = undefined;
    const first_four = try @import("mistral5_model.zig").rows(inputs, 0, 4);
    defer api.free(first_four);
    try pickDraftBatch(&m, first_four, &batch);
    for (0..trials) |i| {
        const row: c_int = @intCast(i);
        const input_row = try api.slice(inputs, &.{ row, 0 }, &.{ row + 1, d }, &.{ 1, 1 });
        defer api.free(input_row);
        full = true;
        const exact = try pickDraft(&m, input_row);
        try std.testing.expectEqual((i * 7919 + 1573) % v, exact.id);
        full = false;
        const solo = try pickDraft(&m, input_row);
        try std.testing.expectEqual(exact.id, solo.id);
        if (i < batch.len) {
            try std.testing.expectEqual(solo.id, batch[i].id);
            try std.testing.expect(@abs(solo.conf - batch[i].conf) < 1e-4);
        }
    }
    try std.testing.expectEqual(2, m.storage.map.count());
}

fn checkBucketTail() !void {
    const v = 5 * buckets + 3;
    const d = 3072;
    const x = try api.zeros(&.{ 1, d }, .bfloat16);
    defer api.free(x);
    const codes = try api.zeros(&.{ v, d / 32 }, .uint32);
    defer api.free(codes);
    // All rows disagree. The smallest scale wins, with a tie across SIMD groups.
    var scales: [v]f16 = @splat(2);
    scales[v - 1] = 0;
    scales[4 * buckets + 1] = 1;
    scales[buckets + 1] = 1;
    const sc = try api.newData(&scales, &.{v}, .float16);
    defer api.free(sc);
    var cfg: api.KernelConfig = .{ .grid = .{ 128 * buckets, 1, 1 }, .group = .{ 128, 1, 1 } };
    try cfg.addOutput(&.{buckets}, .uint32);
    const ids = try api.launch1(try mlp.kernel(specs[1]), &.{ x, codes, sc }, &cfg);
    defer api.free(ids);
    const winners = try api.data(u32, ids);
    for (winners, 0..) |id, b| try std.testing.expectEqual(@as(u32, @intCast(switch (b) {
        1 => buckets + 1,
        2 => v - 1,
        else => b,
    })), id);
}
