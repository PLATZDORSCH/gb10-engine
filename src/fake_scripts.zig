//! Token sequences for the fake engine, recorded from the reference server
//! (see tools/gen_parse_golden.py and tests/golden/parse_recordings.jsonl).
const TokenId = @import("engine_api.zig").TokenId;

/// A short reasoning block followed by the text "51" and the end of turn.
pub const reasoning_then_text = [_]TokenId{
    200001, 200008, 371,    150409, 159306, 150239, 149876, 150107, 13, 220,    68107,  9,
    18,     196977, 220,    69387,  13,     170289, 150893, 150130, 13, 174520, 149923, 151469,
    150311, 13,     200010, 200001, 200004, 69387,  200010, 200006,
};

/// A reasoning block followed by one get_weather tool call.
pub const tool_call = [_]TokenId{
    200001, 200008, 371,    150409, 171960, 149882, 151272, 150055, 62,     30847, 149887, 152717,
    150386, 13,     170289, 150054, 151955, 13,     170289, 154573, 150819, 30,    151301, 153783,
    13,     151860, 220,    41276,  152482, 13,     157995, 150055, 62,     30847, 149899, 152652,
    152717, 13,     151646, 152412, 149899, 150313, 13,     200010, 200001, 832,   62,     30847,
    200049, 90,     1,      930,    1,      25,     1,      832,    62,     30847, 1,      11,
    1,      70747,  1,      25,     90,     1,      2958,   1,      25,     1,     3967,   1,
    11,     1,      2095,   1,      25,     1,      41276,  1,      92,     92,    200010, 200006,
};

/// A reasoning block followed by a text answer with umlauts and emoji.
pub const unicode_text = [_]TokenId{
    200001, 200008, 371,    150409, 171960, 149881, 156748, 25,     196980, 33635,  786,    300,
    150599, 150020, 25,     150263, 103465, 167505, 70752,  220,    110689, 105041, 1,      152038,
    196980, 3256,   150130, 149899, 25,     150263, 103465, 167505, 70752,  220,    110689, 105041,
    1,      13,     170289, 150400, 152703, 149890, 150379, 11,     149923, 151469, 13,     174520,
    220,    40688,  152105, 13,     150166, 150261, 149882, 153522, 153672, 150506, 13,     154879,
    150130, 149890, 13,     200010, 200001, 200004, 2702,   103465, 167505, 70752,  220,    110689,
    105041, 200010, 200006,
};

/// Scripts in the order the fake engine indexes them by request seed.
pub const all = [_][]const TokenId{ &reasoning_then_text, &tool_call, &unicode_text };
