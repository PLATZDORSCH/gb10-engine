const std = @import("std");

const nvcc = "/usr/local/cuda/bin/nvcc";

/// Every file that is part of the kernel translation unit. kernels.cu
/// includes the others, so they are listed here only for cache invalidation.
const kernel_sources = [_][]const u8{
    "kernels/kernels.cu",
    "kernels/common.cuh",
    "kernels/probe.cu",
    "kernels/trunk.cu",
    "kernels/moe.cu",
    "kernels/attention.cu",
    "kernels/dspark.cu",
    "kernels/qwen.cu",
    "kernels/qwen_dims.cuh",
    "kernels/bonsai.cu",
};

/// Golden files the frontend tests load (see tools/gen_*_golden.py).
const frontend_golden_files = [_][]const u8{
    "tok_cases.bin",
    "tok_sweep.bin",
    "chat_fixtures.jsonl",
    "parse_recordings.jsonl",
    "qwen_tok/tok_cases.bin",
    "qwen_tok/tok_sweep.bin",
    "qwen_chat/fixtures.jsonl",
    "qwen_chat/fixtures_qwen38.jsonl",
};

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.option(std.lang.Optimize, "optimize", "debug, safe, fast or small (default fast)") orelse .fast;

    // GPU kernels: CUDA C++ compiled ahead of time for the GB10 (sm_121a).
    // FMA contraction is off because the reference numerics depend on it.
    const cubin_cmd = b.addSystemCommand(&.{
        nvcc,
        "-arch=sm_121a",
        "--fmad=false",
        "-O3",
        "-std=c++17",
        "-cubin",
        "-o",
    });
    const cubin = cubin_cmd.addOutputFileArg("kernels.cubin");
    cubin_cmd.addFileArg(b.path(kernel_sources[0]));
    for (kernel_sources[1..]) |src| cubin_cmd.addFileInput(b.path(src));

    const exe = b.addExecutable(.{
        .name = "gb10-engine",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/main.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        }),
    });
    exe.root_module.addAnonymousImport("kernels_cubin", .{ .root_source_file = cubin });

    // Locations the frontend tests read reference data from.
    const model_dir = b.option([]const u8, "model-dir", "model directory used by tests") orelse "/opt/vllm/models/Inkling-2-Mini";
    const build_options = b.addOptions();
    build_options.addOption([]const u8, "model_dir", model_dir);
    const qwen_model_dir = b.option([]const u8, "qwen-model-dir", "Qwen3.5 model directory used by tests") orelse "/opt/vllm/models/Qwen3.5-9B";
    build_options.addOption([]const u8, "qwen_model_dir", qwen_model_dir);
    build_options.addOption([]const u8, "golden_dir", "tests/golden");
    exe.root_module.addOptions("build_options", build_options);
    exe.root_module.linkSystemLibrary("cuda", .{});
    // cuBLAS for large (prefill) matrix products.
    exe.root_module.addLibraryPath(.{ .cwd_relative = "/usr/local/cuda/targets/sbsa-linux/lib" });
    exe.root_module.addRPath(.{ .cwd_relative = "/usr/local/cuda/targets/sbsa-linux/lib" });
    exe.root_module.linkSystemLibrary("cublas", .{});
    b.installArtifact(exe);

    const run_step = b.step("run", "Run the engine");
    const run_cmd = b.addRunArtifact(exe);
    run_step.dependOn(&run_cmd.step);
    run_cmd.step.dependOn(b.getInstallStep());
    run_cmd.addPassthruArgs();

    const exe_tests = b.addTest(.{ .root_module = exe.root_module });
    const test_step = b.step("test", "Run unit tests");
    const run_tests = b.addRunArtifact(exe_tests);
    // The frontend tests read their golden files at run time, relative to
    // the build root; listing them makes a regenerated file rerun the tests.
    run_tests.setCwd(b.path("."));
    for (frontend_golden_files) |name| run_tests.addFileInput(b.path(b.pathJoin(&.{ "tests/golden", name })));
    test_step.dependOn(&run_tests.step);

    // Opt-in: the exhaustive tokenizer sweep (every Unicode scalar value in
    // several contexts) and a large fuzz set. Generate the data first with
    //   python tools/gen_tokenizer_golden.py --full tests/golden-full
    const golden_full = b.option([]const u8, "golden-full", "directory with tok_sweep_full.bin and tok_fuzz_full.bin") orelse "tests/golden-full";
    const sweep_step = b.step("test-tokenizer-full", "Check the tokenizer against the exhaustive golden sweep");
    const run_sweep = b.addRunArtifact(exe);
    run_sweep.setCwd(b.path("."));
    run_sweep.addArgs(&.{
        "tokenize",                                         "--model-dir",                                       model_dir,
        "--check",                                          b.pathJoin(&.{ golden_full, "tok_sweep_full.bin" }), "--check",
        b.pathJoin(&.{ golden_full, "tok_fuzz_full.bin" }),
    });
    sweep_step.dependOn(&run_sweep.step);

    // Opt-in: the same for the Qwen3.5 tokenizer. Generate the data with
    //   python tools/gen_qwen_tokenizer_golden.py --full tests/golden-full-qwen
    const qwen_full = b.option([]const u8, "golden-full-qwen", "directory with the Qwen sweep and fuzz files") orelse "tests/golden-full-qwen";
    const qwen_sweep_step = b.step("test-qwen-tokenizer-full", "Check the Qwen tokenizer against the exhaustive golden sweep");
    const run_qwen_sweep = b.addRunArtifact(exe);
    run_qwen_sweep.setCwd(b.path("."));
    run_qwen_sweep.addArgs(&.{
        "tokenize",                                    "--model-dir",                                       qwen_model_dir,
        "--check",                                     b.pathJoin(&.{ qwen_full, "tok_sweep_full.bin" }), "--check",
        b.pathJoin(&.{ qwen_full, "tok_fuzz_full.bin" }),
    });
    qwen_sweep_step.dependOn(&run_qwen_sweep.step);

    // Opt-in: drive the server (with the fake engine) over real HTTP using
    // curl and, if importable, the OpenAI Python client.
    const python = b.option([]const u8, "python", "interpreter for tools/e2e_server.py") orelse "python3";
    const e2e_step = b.step("test-e2e", "End-to-end check of the HTTP server with the fake engine");
    const run_e2e = b.addSystemCommand(&.{ python, "tools/e2e_server.py", "--binary" });
    run_e2e.addArtifactArg(exe);
    run_e2e.setCwd(b.path("."));
    e2e_step.dependOn(&run_e2e.step);
}
