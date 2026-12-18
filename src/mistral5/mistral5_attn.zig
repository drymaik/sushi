//! NoPE MQA on a contiguous byte cache: [capacity,528] FP8+scales (trunk) or
//! [capacity,1024] BF16 (MTP when fp8_kv_cache=false). Long decode merges FP32 split numerators
//! before the single BF16 output rounding.
const std = @import("std");
const api = @import("../tensor/api.zig");
const A = api.Arr;
const mlp = @import("mistral5_mlp.zig");
const idx = @import("mistral5_index.zig");
pub const fp8_row_bytes: c_int = 528;
pub const bf16_row_bytes: c_int = 1024;
const msl = @import("msl.zig").attn;
pub const store_source = msl.store_source;
pub const attention_source = msl.attention_source;
pub const mma_source = msl.mma_source;
pub const specs = msl.specs;

/// Auto-detects head count (16 Nano / 32 Flash) from `q` and FP8 (528 B) vs BF16 (1024 B) from `cache`.
pub fn attention(q: A, k: A, v: A, cache: A, p0: c_int, picks: ?A) !A {
    const q_dims = api.getShape(q);
    if (q_dims.len != 2 or q_dims[0] <= 0 or q_dims[1] <= 0 or @rem(q_dims[1], 256) != 0 or api.dtype(q) != .bfloat16) return error.TensorShape;
    const t = q_dims[0];
    const q_width = q_dims[1];
    const n_heads = @divExact(q_width, 256);
    if (n_heads > 128) return error.TensorShape;
    try mlp.check(k, .bfloat16, &.{ t, 256 });
    try mlp.check(v, .bfloat16, &.{ t, 256 });
    const c_dims = api.getShape(cache);
    if (c_dims.len != 2 or (c_dims[1] != fp8_row_bytes and c_dims[1] != bf16_row_bytes)) return error.TensorShape;
    const fp8 = c_dims[1] == fp8_row_bytes;
    try idx.capacity(cache, c_dims[1], p0, t);
    if (picks) |ids| try mlp.check(ids, .int32, &.{ t, idx.topk }) else if (p0 + t > idx.topk) return error.MissingIndices;
    const start = try api.newData(&p0, &.{1}, .int32);
    defer api.free(start);
    var cfg: api.KernelConfig = .{ .grid = .{ 128, t, 1 }, .group = .{ 32, 1, 1 } };
    try cfg.addOutput(c_dims, .uint8);
    try cfg.addTemplate("FP8", .{ .boolean = fp8 });
    try api.launchInPlace(try mlp.kernel(specs[0]), &.{ k, v, start }, &cfg, &.{cache});
    const inputs = [_]A{ q, cache, picks orelse start, start };
    switch (try attentionConfig(&cfg, t, n_heads, fp8, p0)) {
        inline 1, 2 => |i| return api.launch1(try mlp.kernel(specs[i]), &inputs, &cfg),
        3 => {
            const parts = try api.launch2(try mlp.kernel(specs[3]), &inputs, &cfg);
            defer for (parts) |part| api.free(part);
            try reduceConfig(&cfg, t, n_heads);
            return api.launch1(try mlp.kernel(specs[4]), &parts, &cfg);
        },
        else => unreachable,
    }
}

fn reduceConfig(cfg: *api.KernelConfig, t: c_int, n_heads: c_int) !void {
    cfg.* = .{ .grid = .{ n_heads * 256, t, 1 }, .group = .{ 256, 1, 1 } };
    try cfg.addOutput(&.{ t, n_heads * 256 }, .bfloat16);
    try cfg.addTemplate("N_HEADS", .{ .int = n_heads });
}

fn attentionConfig(cfg: *api.KernelConfig, t: c_int, n_heads: c_int, fp8: bool, p0: c_int) !usize {
    const mma = @rem(n_heads, 16) == 0 and t >= 16;
    const split = @rem(n_heads, 16) == 0 and t < 16 and p0 + t >= 256;
    if (split) {
        const splits: c_int = 8;
        // Keep enough independent groups for narrow decode. Wider batches share each decoded row.
        const group_heads: c_int = if (!fp8 or t < 3) 1 else if (n_heads * t < 96) 2 else 4;
        cfg.* = .{ .grid = .{ @divExact(n_heads, group_heads) * splits * 128, t, 1 }, .group = .{ 128, 1, 1 } };
        try cfg.addOutput(&.{ t, n_heads, splits, 256 }, .float32);
        try cfg.addOutput(&.{ t, n_heads, splits, 2 }, .float32);
        try cfg.addTemplate("N_HEADS", .{ .int = n_heads });
    } else {
        try reduceConfig(cfg, t, n_heads);
        if (mma) {
            cfg.grid[0] = @divExact(n_heads, 16) * 256;
        }
    }
    try cfg.addTemplate("FP8", .{ .boolean = fp8 });
    return if (mma) 2 else if (split) 3 else 1;
}

pub const Weights = struct { wq: A, wk: A, wv: A, wo: A };

pub fn forward(x: A, w: Weights, cache: A, p0: c_int, picks: ?A) !A {
    const q = try mlp.linear(x, w.wq);
    defer api.free(q);
    const k = try mlp.linear(x, w.wk);
    defer api.free(k);
    const v = try mlp.linear(x, w.wv);
    defer api.free(v);
    const y = try attention(q, k, v, cache, p0, picks);
    defer api.free(y);
    return mlp.linear(y, w.wo);
}

pub const Row = extern struct { data: [512]u8, scales: [4]f32 };
pub const Bf16Row = struct { k: [256]f32, v: [256]f32 };

pub fn packRef(k: *const [256]f32, v: *const [256]f32) Row {
    var row: Row = undefined;
    for (0..4) |g| {
        const x = if (g < 2) k else v;
        const block = idx.quantRef(x[(g % 2) * 128 ..][0..128], 0);
        @memcpy(row.data[g * 128 ..][0..128], &block.data);
        row.scales[g] = block.scale;
    }
    return row;
}

pub fn packBf16Ref(k: *const [256]f32, v: *const [256]f32) Bf16Row {
    var row: Bf16Row = undefined;
    for (&row.k, k) |*d, s| d.* = mlp.bf(s);
    for (&row.v, v) |*d, s| d.* = mlp.bf(s);
    return row;
}

/// Single head FP8 KV, explicit subset when picks are supplied.
pub fn attendRef(q: *const [256]f32, cache: []const Row, visible: usize, picks: ?[]const i32) [256]f32 {
    return partialRef(q, cache, visible, picks, 0, 1).finish();
}

const Partial = struct {
    y: [256]f32 = @splat(0),
    m: f32 = -std.math.inf(f32),
    z: f32 = 0,

    fn finish(self: *const Partial) [256]f32 {
        var y = self.y;
        if (self.z > 0) for (&y) |*r| {
            r.* = mlp.bf(r.* / self.z);
        };
        return y;
    }
};

fn mergeRef(parts: []const Partial) Partial {
    var result: Partial = .{};
    for (parts) |*part| result.m = @max(result.m, part.m);
    for (parts) |*part| {
        if (part.z == 0) continue;
        const w = @exp(part.m - result.m);
        result.z += w * part.z;
        for (&result.y, part.y) |*r, x| r.* += w * x;
    }
    return result;
}

fn partialRef(q: *const [256]f32, cache: []const Row, visible: usize, picks: ?[]const i32, first: usize, stride: usize) Partial {
    var y: [256]f32 = @splat(0);
    var m = -std.math.inf(f32);
    var z: f32 = 0;
    const n = if (picks) |ids| ids.len else visible;
    var p = first;
    while (p < n) : (p += stride) {
        const j = if (picks) |ids| std.math.cast(usize, ids[p]) orelse continue else p;
        if (j >= visible) continue;
        const row = &cache[j];
        var s: f32 = 0;
        for (q, 0..) |a, i| s += mlp.bf(a) * idx.decode(row.data[i]) * row.scales[i / 128];
        s /= 16;
        const next = @max(m, s);
        const a = if (z > 0) @exp(m - next) else 0;
        const b = @exp(s - next);
        for (&y, 0..) |*r, i| r.* = r.* * a + b * idx.decode(row.data[256 + i]) * row.scales[2 + i / 128];
        z = z * a + b;
        m = next;
    }
    return .{ .y = y, .m = m, .z = z };
}

/// Single head BF16 KV (MTP when fp8_kv_cache=false), explicit subset when picks are supplied.
pub fn attendBf16Ref(q: *const [256]f32, cache: []const Bf16Row, visible: usize, picks: ?[]const i32) [256]f32 {
    var y: [256]f32 = @splat(0);
    var m = -std.math.inf(f32);
    var z: f32 = 0;
    for (0..if (picks) |ids| ids.len else visible) |p| {
        const j = if (picks) |ids| std.math.cast(usize, ids[p]) orelse continue else p;
        if (j >= visible) continue;
        const row = &cache[j];
        var s: f32 = 0;
        for (q, 0..) |a, i| s += mlp.bf(a) * row.k[i];
        s /= 16;
        const next = @max(m, s);
        const a = if (z > 0) @exp(m - next) else 0;
        const b = @exp(s - next);
        for (&y, 0..) |*r, i| r.* = r.* * a + b * row.v[i];
        z = z * a + b;
        m = next;
    }
    if (z > 0) for (&y) |*r| {
        r.* = mlp.bf(r.* / z);
    };
    return y;
}

test "mistral5 NoPE FP8 and BF16 row scales, causal mask and sparse gather" {
    var k: [256]f32 = @splat(0);
    var v: [256]f32 = @splat(0);
    k[128] = 448;
    v[0] = 2;
    const a = packRef(&k, &v);
    const a_bf = packBf16Ref(&k, &v);
    try std.testing.expectEqual(528, @sizeOf(Row));
    try std.testing.expectEqualSlices(f32, &.{ 0, 1, 1.0 / 128.0, 0 }, &a.scales);
    k[0] = 16;
    v[0] = 6;
    const rows = [_]Row{ a, packRef(&k, &v) };
    const bf_rows = [_]Bf16Row{ a_bf, packBf16Ref(&k, &v) };
    var q: [256]f32 = @splat(0);
    q[0] = 1;
    try std.testing.expectEqual(@as(f32, 2), attendRef(&q, &rows, 1, null)[0]);
    try std.testing.expectEqual(@as(f32, 4.9375), attendRef(&q, &rows, 2, null)[0]);
    try std.testing.expectEqual(@as(f32, 6), attendRef(&q, &rows, 2, &.{ 1, -1 })[0]);
    try std.testing.expectEqual(@as(f32, 2), attendBf16Ref(&q, &bf_rows, 1, null)[0]);
    try std.testing.expectEqual(@as(f32, 4.9375), attendBf16Ref(&q, &bf_rows, 2, null)[0]);
    try std.testing.expectEqual(@as(f32, 6), attendBf16Ref(&q, &bf_rows, 2, &.{ 1, -1 })[0]);
}

test "mistral5 sparse MQA Nano and Flash launch geometry and cache modes" {
    for ([_]c_int{ 1, 2, 4, 8, 16, 32, 17 }) |heads| {
        for ([_]bool{ true, false }) |fp8| {
            for ([_]c_int{ 1, 2, 3, 5, 6, 7, 15, 16, 19 }) |t| {
                var cfg: api.KernelConfig = .{};
                const spec = specs[try attentionConfig(&cfg, t, heads, fp8, 255 - t)];
                const fallback = heads < 16 or heads == 17 or t < 16;
                try std.testing.expectEqualStrings(if (fallback) "sushi_m5_sparse_mqa" else "sushi_m5_sparse_mqa_mma", spec.name);
                try std.testing.expectEqual([3]c_int{ if (fallback) heads * 256 else @divExact(heads, 16) * 256, t, 1 }, cfg.grid);
                try std.testing.expectEqual([3]c_int{ 256, 1, 1 }, cfg.group);
                try std.testing.expectEqual(1, cfg.n_out);
                try std.testing.expectEqual(2, cfg.out_ndims[0]);
                try std.testing.expectEqualSlices(c_int, &.{ t, heads * 256 }, cfg.out_shapes[0][0..2]);
                try std.testing.expectEqual(.bfloat16, cfg.out_dtypes[0]);
                try std.testing.expectEqual(heads, cfg.targs[0].value.int);
                try std.testing.expectEqual(fp8, cfg.targs[1].value.boolean);
                for ([_]c_int{ 256, 9216 }) |end| {
                    var long: api.KernelConfig = .{};
                    const selected = specs[try attentionConfig(&long, t, heads, fp8, end - t)];
                    if (@rem(heads, 16) != 0 or t >= 16) {
                        try std.testing.expectEqualStrings(spec.name, selected.name);
                        continue;
                    }
                    try std.testing.expectEqualStrings("sushi_m5_sparse_mqa_split", selected.name);
                    const groups = if (!fp8 or t < 3) heads else if (heads == 16 and t < 6) @as(c_int, 8) else @divExact(heads, 4);
                    try std.testing.expectEqual([3]c_int{ groups * 8 * 128, t, 1 }, long.grid);
                    try std.testing.expectEqual([3]c_int{ 128, 1, 1 }, long.group);
                    try std.testing.expectEqual(fp8, long.targs[1].value.boolean);
                    try std.testing.expectEqual(2, long.n_out);
                    for ([_]c_int{ 256, 2 }, 0..) |width, i| {
                        try std.testing.expectEqualSlices(c_int, &.{ t, heads, 8, width }, long.out_shapes[i][0..long.out_ndims[i]]);
                        try std.testing.expectEqual(.float32, long.out_dtypes[i]);
                    }
                    try reduceConfig(&long, t, heads);
                    try std.testing.expectEqual(cfg.grid, long.grid);
                    try std.testing.expectEqual(cfg.group, long.group);
                    try std.testing.expectEqualSlices(c_int, &.{ t, heads * 256 }, long.out_shapes[0][0..2]);
                    try std.testing.expectEqual(.bfloat16, long.out_dtypes[0]);
                }
            }
        }
    }
}

test "mistral5 split MQA matches attendRef after BF16 rounding" {
    var q: [256]f32 = @splat(0);
    q[0] = 1;
    var rows: [9]Row = undefined;
    for (&rows, 0..) |*row, i| {
        var k: [256]f32 = @splat(0);
        k[0] = @floatFromInt(i * 8);
        var v: [256]f32 = undefined;
        for (&v, 0..) |*x, d| x.* = @floatFromInt(1 + i + d % 4);
        row.* = packRef(&k, &v);
    }
    var ids: [257]i32 = undefined;
    for (&ids, 0..) |*id, i| id.* = if (i < 33) -1 else @intCast(i / 33 + i % 2);
    for (0..2) |_| {
        const expected = attendRef(&q, &rows, rows.len, &ids);
        var parts: [8]Partial = undefined;
        const chunk = (ids.len + 7) / 8;
        for (&parts, 0..) |*part, sp| {
            const range = ids[sp * chunk .. @min(ids.len, (sp + 1) * chunk)];
            var groups: [4]Partial = undefined;
            for (&groups, 0..) |*group, sg| group.* = partialRef(&q, &rows, rows.len, range, sg, 4);
            part.* = mergeRef(&groups);
        }
        try std.testing.expectEqualSlices(f32, &expected, &mergeRef(&parts).finish());
        @memset(&ids, -1);
    }
}
