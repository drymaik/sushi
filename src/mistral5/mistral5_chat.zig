//! Mistral 5 chat framing. The pinned template keeps protocol tokens separate
//! from message bytes when Sushi renders spans for the tokenizer.
const std = @import("std");
const eff = @import("../effort.zig");
const chat = @import("../chat.zig");
const tpl = @import("../template/template.zig");
const testing = std.testing;

pub const model_types = [_][]const u8{ "mistral5", "mistral_large5" };
pub const fixtures = @import("mistral5_fixtures.zig");
pub const default_effort: eff.Effort = .high;
pub const think_off_refusal = "Mistral 5 supports low, high and max reasoning effort. Thinking cannot be disabled.";
pub const effort: eff.Offer = .{ .table = eff.makeSpec("mistral5", "Mistral 5", &.{ .low, .high, .max }, &.{}, false, .{ .default = .high, .rows = .{
    .{ .offered = false },
    .{ .offered = true, .sends = .{ .word = .low } },
    .{ .offered = false },
    .{ .offered = true, .sends = .{ .word = .high } },
    .{ .offered = false },
    .{ .offered = true, .sends = .{ .word = .max } },
} }) };
pub const think_open = "[THINK]";
pub const think_close = "[/THINK]";
pub const call_opener = "[TOOL_CALLS]";
pub const call_id = "[CALL_ID]";
pub const args_opener = "[ARGS]";
pub const sampling_defaults = .{ .temperature = 1.0, .top_p = 1.0, .min_p = 0.005 };

pub fn samplingDefaults(config: anytype) void {
    if (config.gen_temperature == null) config.gen_temperature = sampling_defaults.temperature;
    if (config.gen_top_p == null) config.gen_top_p = sampling_defaults.top_p;
    if (@hasField(@TypeOf(config.*), "gen_min_p") and config.gen_min_p == null) config.gen_min_p = sampling_defaults.min_p;
}

pub const pin: @import("../arch/chat.zig").Pin = .{ .template = release_template, .image_placeholder = "[IMG]" };

pub const release_template =
    \\<s>
    \\{%- set state = namespace(first=true) -%}
    \\{%- set level = reasoning_effort | default('high', true) -%}
    \\{%- if level not in ['low','high','max'] -%}{{ raise_exception('Unsupported Mistral reasoning effort') }}{%- endif -%}
    \\{%- for m in messages -%}
    \\  {%- if m.role == 'system' -%}
    \\    [SYSTEM_PROMPT]{{ m.content or '' }}[/SYSTEM_PROMPT]
    \\  {%- elif m.role == 'user' -%}
    \\    {%- if state.first -%}
    \\      {%- if tools is defined and tools -%}[AVAILABLE_TOOLS]{{ tools | tojson(ensure_ascii=false) }}[/AVAILABLE_TOOLS]{%- endif -%}
    \\      [MODEL_SETTINGS]{"reasoning_effort":"{{ level }}"}[/MODEL_SETTINGS]
    \\      {%- set state.first = false -%}
    \\    {%- endif -%}
    \\    [INST]{{ m.content or '' }}[/INST]
    \\  {%- elif m.role == 'assistant' -%}
    \\    {%- if m.reasoning_content is defined and m.reasoning_content -%}[THINK]{{ m.reasoning_content }}[/THINK]{%- endif -%}
    \\    {{- m.content or '' -}}
    \\    {%- for c in m.tool_calls or [] -%}
    \\      [TOOL_CALLS]{{ c.function.name }}
    \\      {%- set args = c.function.arguments -%}
    \\      [ARGS]{{ (args | fromjson if args is string else args) | tojson(ensure_ascii=false) }}
    \\    {%- endfor -%}
    \\    </s>
    \\  {%- elif m.role == 'tool' -%}
    \\    [TOOL_RESULTS]{{ m.content or '' }}[/TOOL_RESULTS]
    \\  {%- else -%}{{ raise_exception('Unsupported Mistral role') }}
    \\  {%- endif -%}
    \\{%- endfor -%}
;

/// Render OpenAI JSON in the caller's request arena. Serving uses the same
/// template through pin so it can retain the provenance of input bytes.
pub fn renderPrompt(arena: std.mem.Allocator, messages: []const u8, tools: ?[]const u8, level: ?eff.Effort) ![]const u8 {
    const arms = effort.table.table.offeredArms();
    const chosen = eff.findEffortArm(arms.slice(), level orelse default_effort) orelse return error.UnsupportedEffort;
    const extra = try std.json.Stringify.valueAlloc(arena, .{ .reasoning_effort = eff.templateValue(chosen) }, .{});
    var diag: tpl.Diagnostic = .{};
    return tpl.renderJson(arena, .{ .template = release_template, .messages_json = messages, .tools_json = tools, .extra_json = extra, .add_generation_prompt = true }, &diag);
}

/// A partial thought is never answer text. Only an initial opener is
/// structural, since the answer or a JSON string may quote the tags.
pub fn splitThinking(text: []const u8) @import("../think_tags.zig").ThinkSplit {
    const start = std.mem.trimStart(u8, text, " \t\r\n");
    if (!std.mem.startsWith(u8, start, think_open)) return .{ .reasoning_content = null, .content = text };
    const rest = start[think_open.len..];
    const end = std.mem.indexOf(u8, rest, think_close) orelse return .{ .reasoning_content = rest, .content = "" };
    return .{ .reasoning_content = rest[0..end], .content = rest[end + think_close.len ..], .closed = true };
}

fn validAtom(s: []const u8) bool {
    return s.len != 0 and std.mem.indexOfAny(u8, s, "[] \t\r\n") == null;
}

/// The caller owns the array. Its strings borrow text. Native ID-less
/// v15 calls leave id empty for the wire layer to assign.
pub fn parseToolCalls(a: std.mem.Allocator, text: []const u8) !?[]chat.ToolCall {
    const content = splitThinking(text).content;
    var tail = content[std.mem.indexOf(u8, content, call_opener) orelse return null ..];
    var calls: std.ArrayList(chat.ToolCall) = .empty;
    defer calls.deinit(a);
    while (std.mem.startsWith(u8, tail, call_opener)) {
        tail = tail[call_opener.len..];
        const args = std.mem.indexOf(u8, tail, args_opener) orelse return null;
        const header = tail[0..args];
        const split = std.mem.indexOf(u8, header, call_id);
        const name = header[0 .. split orelse header.len];
        const id = if (split) |i| header[i + call_id.len ..] else "";
        if (!validAtom(name) or (split != null and !validAtom(id))) return null;
        tail = std.mem.trimStart(u8, tail[args + args_opener.len ..], " \t\r\n");
        if (tail.len == 0 or tail[0] != '{') return null;
        var scanner = std.json.Scanner.initCompleteInput(a, tail);
        defer scanner.deinit();
        scanner.skipValue() catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return null,
        };
        try calls.append(a, .{ .id = id, .name = name, .arguments = tail[0..scanner.cursor] });
        tail = std.mem.trimStart(u8, tail[scanner.cursor..], " \t\r\n");
    }
    if (tail.len != 0 and !std.mem.eql(u8, tail, "</s>")) return null;
    return try calls.toOwnedSlice(a);
}

test "Mistral v15 effort and prompt bytes" {
    const messages =
        \\[{"role":"system","content":"Be brief."},{"role":"user","content":"Hi"}]
    ;
    const arms = effort.table.table.offeredArms();
    try testing.expectEqual(@as(usize, 3), arms.len);
    try testing.expect(!effort.table.off_offerable);
    try testing.expectEqual(eff.Effort.high, effort.table.table.default);
    for ([_]?eff.Effort{ null, .low, .high, .max }) |word| {
        var arena = std.heap.ArenaAllocator.init(testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const expected = try std.fmt.allocPrint(a, "<s>[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][MODEL_SETTINGS]{{\"reasoning_effort\":\"{s}\"}}[/MODEL_SETTINGS][INST]Hi[/INST]", .{@tagName(word orelse .high)});
        try testing.expectEqualStrings(expected, try renderPrompt(a, messages, null, word));
    }
    try testing.expectError(error.UnsupportedEffort, renderPrompt(testing.allocator, messages, null, .medium));
}

test "Mistral v15 thoughts and parallel tool calls preserve JSON strings and IDs" {
    const text =
        \\[THINK][TOOL_CALLS]fake[CALL_ID]bad[ARGS]{}[/THINK]ok[TOOL_CALLS]find[CALL_ID]abc[ARGS]{"s":"}[TOOL_CALLS]"}[TOOL_CALLS]next[CALL_ID]xyz[ARGS]{"n":[{}]}</s>
    ;
    const split = splitThinking(text);
    try testing.expect(split.closed);
    try testing.expectEqualStrings("[TOOL_CALLS]fake[CALL_ID]bad[ARGS]{}", split.reasoning_content.?);
    try testing.expect(std.mem.startsWith(u8, split.content, "ok"));
    try testing.expectEqualStrings("", splitThinking("[THINK]partial").content);
    try testing.expectEqualStrings("plain", splitThinking("plain").content);
    const calls = (try parseToolCalls(testing.allocator, text)).?;
    defer testing.allocator.free(calls);
    try testing.expectEqual(2, calls.len);
    try testing.expectEqualStrings("find", calls[0].name);
    try testing.expectEqualStrings("abc", calls[0].id);
    try testing.expectEqualStrings("{\"s\":\"}[TOOL_CALLS]\"}", calls[0].arguments);
    try testing.expectEqualStrings("xyz", calls[1].id);
    for ([_][]const u8{ "[TOOL_CALLS]f[CALL_ID][ARGS]{}", "[TOOL_CALLS]f[CALL_ID]a[ARGS]{bad}", "[TOOL_CALLS]f[CALL_ID]a[ARGS]{", "[THINK][TOOL_CALLS]f[CALL_ID]a[ARGS]{}" }) |bad|
        try testing.expect(try parseToolCalls(testing.allocator, bad) == null);
}

test "Mistral v15 settings only on first user, tool history and native ID-less calls" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const messages =
        \\[{"role":"user","content":"Hi"},{"role":"assistant","reasoning_content":"why","tool_calls":[{"id":"a","function":{"name":"f","arguments":"{\"x\":1}"}}]},{"role":"tool","content":"yes","tool_call_id":"a"},{"role":"assistant","content":"ok"},{"role":"user","content":"Bye"}]
    ;
    const expected =
        \\<s>[AVAILABLE_TOOLS][{"name": "f"}][/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort":"high"}[/MODEL_SETTINGS][INST]Hi[/INST][THINK]why[/THINK][TOOL_CALLS]f[ARGS]{"x": 1}</s>[TOOL_RESULTS]yes[/TOOL_RESULTS]ok</s>[INST]Bye[/INST]
    ;
    try testing.expectEqualStrings(expected, try renderPrompt(arena.allocator(), messages, "[{\"name\":\"f\"}]", null));
    const calls = (try parseToolCalls(testing.allocator, "[TOOL_CALLS]f[ARGS]{}")).?;
    defer testing.allocator.free(calls);
    try testing.expectEqualStrings("", calls[0].id);
    try testing.expectEqualStrings("{}", calls[0].arguments);
}

test "Mistral v15 sampling defaults preserve explicit settings" {
    var config = struct { gen_temperature: ?f32 = null, gen_top_p: ?f32 = null, gen_min_p: ?f32 = null }{};
    samplingDefaults(&config);
    try testing.expectEqual(@as(f32, 1), config.gen_temperature.?);
    try testing.expectEqual(@as(f32, 1), config.gen_top_p.?);
    try testing.expectEqual(@as(f32, 0.005), config.gen_min_p.?);
    var existing = struct { gen_temperature: ?f32 = 0, gen_top_p: ?f32 = 0.75 }{};
    samplingDefaults(&existing);
    try testing.expectEqual(@as(f32, 0), existing.gen_temperature.?);
    try testing.expectEqual(@as(f32, 0.75), existing.gen_top_p.?);
}

test "Mistral v15 chat config loads without tokenizer_config.json and reports dialect/think facts" {
    const tool_syntax = @import("../tool_syntax.zig");
    const a = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(io, &path_buf);
    const dir_path = path_buf[0..dir_len];

    var cfg = try chat.loadChatConfig(io, a, dir_path, "mistral5");
    defer cfg.deinit();

    try testing.expect(chat.templateSupportsThinking(&cfg));
    try testing.expectEqualStrings("[THINK]", chat.templateThinkOpener(&cfg).?);
    try testing.expectEqual(@as(?tool_syntax.Dialect, .mistral), try chat.callDialect(a, &cfg));
    const opener = (try chat.callOpener(a, &cfg)).?;
    defer a.free(opener);
    try testing.expectEqualStrings("[TOOL_CALLS]", opener);
    const sep = (try chat.answerSeparator(a, &cfg)).?;
    defer a.free(sep);
    try testing.expectEqualStrings("", sep);

    // Real printedFacts() from assistantTurnRenders must mask framing ([INST], [SYSTEM_PROMPT],
    // [MODEL_SETTINGS], unused [CALL_ID]) while keeping [THINK], [/THINK], [TOOL_CALLS], [ARGS], and </s> unmasked.
    const tokenizer_mod = @import("../text/tokenizer.zig");
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena.allocator(), &.{
        "<s>",              "</s>",              "[INST]",            "[/INST]",            "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]",
        "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]", "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]", "[TOOL_RESULTS]",  "[/TOOL_RESULTS]",
        "[TOOL_CALLS]",     "[CALL_ID]",         "[ARGS]",            "[THINK]",            "[/THINK]",        "[IMG]",
    });
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    const eos_id = tok.special_tokens.get("</s>").?;
    const img_id = tok.special_tokens.get("[IMG]").?;
    try tok.bindTemplate(cfg.printedFacts(), &.{eos_id}, &.{img_id});
    for ([_][]const u8{ "[INST]", "[/INST]", "[SYSTEM_PROMPT]", "[MODEL_SETTINGS]", "[IMG]" }) |sp| {
        try testing.expect(std.mem.indexOfScalar(u32, tok.reserved_ids, tok.special_tokens.get(sp).?) != null);
    }
    for ([_][]const u8{ "</s>", "[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]" }) |sp| {
        try testing.expect(std.mem.indexOfScalar(u32, tok.reserved_ids, tok.special_tokens.get(sp).?) == null);
    }
}

fn testChatConfig() !chat.ChatConfig {
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(io, &path_buf);
    return chat.loadChatConfig(io, testing.allocator, path_buf[0..dir_len], "mistral5");
}

test "mistral5 empty system and tool content render empty" {
    const a = testing.allocator;
    var cfg = try testChatConfig();
    defer cfg.deinit();

    const calls = [_]chat.ToolCall{.{ .id = "c1", .name = "mkdir", .arguments = "{\"dir\":\"x\"}" }};
    const msgs = [_]chat.Message{
        .{ .role = "system", .content = "" },
        .{ .role = "user", .content = "create dir" },
        .{ .role = "assistant", .content = "", .tool_calls = &calls },
        .{ .role = "tool", .content = "", .tool_call_id = "c1" },
    };
    const rendered = try chat.renderChatTemplate(a, &msgs, &cfg, null, null, true, "high", false);
    defer a.free(rendered);

    const want = "<s>[SYSTEM_PROMPT][/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\":\"high\"}[/MODEL_SETTINGS][INST]create dir[/INST][TOOL_CALLS]mkdir[ARGS]{\"dir\": \"x\"}</s>[TOOL_RESULTS][/TOOL_RESULTS]";
    try testing.expectEqualStrings(want, rendered);
}

test "mistral5 forced calls use native Tekken v15 [ARGS] framing" {
    const a = testing.allocator;
    var cfg = try testChatConfig();
    defer cfg.deinit();

    var named = (try chat.forcedCallText(a, &cfg, "get_weather")).?;
    defer named.deinit(a);
    try testing.expectEqualStrings("[TOOL_CALLS]get_weather[ARGS]", named.call);

    var req = (try chat.forcedCallText(a, &cfg, null)).?;
    defer req.deinit(a);
    try testing.expectEqualStrings(call_opener, req.call);
    try testing.expectEqual(1, req.name_tails.len);
    try testing.expectEqualStrings(args_opener, req.name_tails[0]);
}

test "mistral5 pinned prompt includes one BOS with add_bos_token" {
    const tokenizer_mod = @import("../text/tokenizer.zig");
    const a = testing.allocator;
    const io = testing.io;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena.allocator(), &.{
        "<s>", "</s>", "[INST]", "[/INST]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]",
    });
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    tok.bos_id = tok.special_tokens.get("<s>").?;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer_config.json", .data = "{\"add_bos_token\": true, \"bos_token\": \"<s>\", \"eos_token\": \"</s>\"}" });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(io, &path_buf);

    var cfg = try chat.loadChatConfig(io, a, path_buf[0..dir_len], "mistral5");
    defer cfg.deinit();

    const msgs = [_]chat.Message{.{ .role = "user", .content = "Hi" }};
    const ids = try chat.formatChat(a, &tok, &msgs, &cfg, null, null, true, "high", false);
    defer a.free(ids);

    const bos = tok.bos_id.?;
    try testing.expect(ids.len >= 2);
    try testing.expectEqual(bos, ids[0]);
    try testing.expect(ids[1] != bos);
}

test "mistral5 model settings preserve effort and default offline requests to high" {
    const a = testing.allocator;
    var cfg = try testChatConfig();
    defer cfg.deinit();

    const msgs = [_]chat.Message{.{ .role = "user", .content = "" }};
    for ([_]?[]const u8{ "low", "high", "max", null }) |level| {
        const rendered = try chat.renderChatTemplate(a, &msgs, &cfg, null, null, level != null, level, false);
        defer a.free(rendered);
        const want = try std.mem.concat(a, u8, &.{ "<s>[MODEL_SETTINGS]{\"reasoning_effort\":\"", level orelse "high", "\"}[/MODEL_SETTINGS][INST][/INST]" });
        defer a.free(want);
        try testing.expectEqualStrings(want, rendered);
    }
}

