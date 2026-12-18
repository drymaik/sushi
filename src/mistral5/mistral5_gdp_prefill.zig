//! One threadgroup shares eight tokens of Q, K and gates across 16 state rows.
const api = @import("../tensor/api.zig");
pub const specs = @import("msl.zig").gdp_prefill.specs;

pub fn launch(heads: c_int) api.KernelConfig {
    return .{ .grid = .{ heads * 4 * 512, 1, 1 }, .group = .{ 512, 1, 1 } };
}
