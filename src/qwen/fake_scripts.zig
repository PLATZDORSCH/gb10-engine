//! Token sequences for the fake engine when it serves a Qwen3.5 directory
//! (ids from `gb10-engine tokenize --special`).
const TokenId = @import("../engine_api.zig").TokenId;

/// Reasoning, `</think>`, the answer "51" and the end of the turn. With
/// thinking off the same ids parse as plain content.
pub const reasoning_then_text = [_]TokenId{ 760, 1156, 6587, 1066, 279, 1324, 13, 198, 248069, 271, 20, 16, 248046 };

/// A sentence and one get_weather call with a string and an integer argument.
pub const tool_call = [_]TokenId{
    40, 668, 1716, 279, 8831, 13, 271, 248058, 198, 27, 1628, 27362, 67017, 29, 198, 27, 15704, 28, 8656, 29, 198, 57590, 198, 510,
    15704, 29, 198, 27, 15704, 28, 13382, 29, 198, 18, 198, 510, 15704, 29, 198, 510, 1628, 29, 198, 248059, 248046,
};

/// A sentence with a flag emoji (two tokens that split a character) and accents.
pub const unicode_text = [_]TokenId{ 57590, 369, 279, 6511, 314, 9338, 10838, 229, 104, 9008, 229, 115, 11, 91603, 571, 50203, 13, 248046 };

/// Scripts in the order the fake engine indexes them by request seed.
pub const all = [_][]const TokenId{ &reasoning_then_text, &tool_call, &unicode_text };
