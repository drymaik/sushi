//! Host-only adaptive serving contracts.
test {
    _ = @import("adaptive_config.zig");
}

test "RDMA storage marks belong to one queue even when the replacement starts at the same sequence" {
    const t = @import("std").testing;
    const storage = @import("tensor/storage.zig");
    var retained: storage.StoreFences = .{};
    retained.update().* = .{ .read_seq = 500, .write_seq = 499 };
    try t.expectEqual(@as(u64, 500), retained.get().last());
    storage.changeRdmaQueue();
    try t.expectEqual(@as(u64, 0), retained.get().last());
    retained.update().read_seq = 1;
    try t.expectEqual(@as(u64, 0), retained.get().write_seq);
    storage.changeRdmaQueue();
    retained.update().write_seq = 1;
    try t.expectEqual(@as(u64, 0), retained.get().read_seq);
    try t.expectEqual(@as(u64, 1), retained.get().last());
}
