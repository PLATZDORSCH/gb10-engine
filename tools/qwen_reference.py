#!/usr/bin/env python3
"""Reference outputs of Qwen3.5 text models from HF transformers (torch path,
no fused kernels), for checking the engine.

Two modes:

  qwen_reference.py logits MODEL_DIR GOLDEN_IN_DIR OUT_DIR
      For every golden case recorded from vLLM (tools/golden_model.py), runs
      the full prompt + greedy continuation through the model in one forward
      and writes a golden file of the same format with transformers' top-20
      log-probabilities for every position. Comparing it with the vLLM file
      measures how far the two references are apart.

  qwen_reference.py dump MODEL_DIR OUT_DIR TOKEN_ID...
      Runs one forward over the given tokens and writes per-layer tensors as
      raw files v<layer>_<name>.<dtype>.<shape>.bin (bf16 as uint16 bits),
      the format of tools/compare_dumps.py.

Run with a venv that has torch + transformers >= 5.3, with `python -I`.
"""
import json
import os
import sys

import torch

from transformers import AutoConfig
from transformers.models.qwen3_5 import modeling_qwen3_5 as mq

TOP = 20


def load(model_dir):
    config = AutoConfig.from_pretrained(model_dir)
    model = mq.Qwen3_5ForConditionalGeneration.from_pretrained(
        model_dir, config=config, dtype=torch.bfloat16, device_map="cuda", attn_implementation="eager"
    )
    model.eval()
    # The checkpoint stores A_log and the gated-norm weights in fp32 and vLLM
    # computes with them in fp32; loading with dtype=bf16 would round them.
    from safetensors import safe_open
    import glob as _glob
    want = {}
    for i, layer in enumerate(model.model.language_model.layers):
        if layer.layer_type == "linear_attention":
            want[f"model.language_model.layers.{i}.linear_attn.A_log"] = layer.linear_attn.A_log
            want[f"model.language_model.layers.{i}.linear_attn.norm.weight"] = layer.linear_attn.norm.weight
    for f in _glob.glob(f"{model_dir}/model.safetensors-*.safetensors"):
        with safe_open(f, "pt") as st:
            for name in st.keys():
                if name in want:
                    want[name].data = st.get_tensor(name).to(device="cuda", dtype=torch.float32)
    return model


def write(out_dir, layer, name, t):
    t = t.detach().contiguous().cpu()
    if t.dtype == torch.bfloat16:
        kind, t = "bf16", t.view(torch.int16)
    else:
        t = t.float()
        kind = "float32"
    shape = "x".join(str(n) for n in t.shape)
    t.numpy().tofile(f"{out_dir}/v{layer:02d}_{name}.{kind}.{shape}.bin")


@torch.no_grad()
def forward_logits(model, ids):
    x = torch.tensor([ids], device="cuda")
    out = model(input_ids=x, use_cache=False)
    return out.logits[0].float().log_softmax(-1)


def mode_logits(model_dir, golden_in, out_dir):
    model = load(model_dir)
    os.makedirs(out_dir, exist_ok=True)
    for f in sorted(os.listdir(golden_in)):
        if not f.endswith(".json"):
            continue
        case = json.load(open(f"{golden_in}/{f}"))
        ids = case["prompt_ids"] + case["gen_ids"]
        lp = forward_logits(model, ids)
        top = lp.topk(TOP, -1)
        rows = [{str(int(i)): float(v) for i, v in zip(ti, tv)} for ti, tv in zip(top.indices.tolist(), top.values.tolist())]
        n = len(case["prompt_ids"])
        res = dict(case)
        res["prompt_top"] = rows[: n - 1]
        res["gen_top"] = rows[n - 1 : n - 1 + len(case["gen_ids"])]
        json.dump(res, open(f"{out_dir}/{f}", "w"))
        print(f, "positions", len(ids), flush=True)


def mode_dump(model_dir, out_dir, ids):
    model = load(model_dir)
    os.makedirs(out_dir, exist_ok=True)
    lm = model.model.language_model
    hooks = []

    def hook(layer, name, output_only=True):
        def fn(mod, args, kwargs, out):
            if not output_only:
                x = args[0] if args else kwargs.get("hidden_states")
                write(out_dir, layer, name + "_in", x[0] if x.dim() == 3 else x)
            o = out[0] if isinstance(out, tuple) else out
            write(out_dir, layer, name, o[0] if o.dim() == 3 else o)
        return fn

    for i, layer in enumerate(lm.layers):
        hooks.append(layer.input_layernorm.register_forward_hook(hook(i, "attn_norm", False), with_kwargs=True))
        mixer = layer.linear_attn if layer.layer_type == "linear_attention" else layer.self_attn
        hooks.append(mixer.register_forward_hook(hook(i, "mixer"), with_kwargs=True))
        hooks.append(layer.post_attention_layernorm.register_forward_hook(hook(i, "mlp_norm", False), with_kwargs=True))
        hooks.append(layer.mlp.register_forward_hook(hook(i, "mlp"), with_kwargs=True))
        hooks.append(layer.register_forward_hook(hook(i, "out"), with_kwargs=True))
        if layer.layer_type == "linear_attention":
            la = layer.linear_attn
            hooks.append(la.in_proj_qkv.register_forward_hook(hook(i, "la_qkv"), with_kwargs=True))
            hooks.append(la.in_proj_z.register_forward_hook(hook(i, "la_z"), with_kwargs=True))
            hooks.append(la.in_proj_a.register_forward_hook(hook(i, "la_a"), with_kwargs=True))
            hooks.append(la.in_proj_b.register_forward_hook(hook(i, "la_b"), with_kwargs=True))
            hooks.append(la.norm.register_forward_hook(hook(i, "la_gated_norm", False), with_kwargs=True))
        else:
            sa = layer.self_attn
            hooks.append(sa.q_proj.register_forward_hook(hook(i, "sa_q"), with_kwargs=True))
            hooks.append(sa.k_proj.register_forward_hook(hook(i, "sa_k"), with_kwargs=True))
            hooks.append(sa.v_proj.register_forward_hook(hook(i, "sa_v"), with_kwargs=True))
            hooks.append(sa.o_proj.register_forward_hook(hook(i, "sa_o", False), with_kwargs=True))
    hooks.append(lm.norm.register_forward_hook(hook(32, "final_norm", False), with_kwargs=True))
    with torch.no_grad():
        x = torch.tensor([ids], device="cuda")
        write(out_dir, 0, "embeds", lm.embed_tokens(x)[0])
        out = model(input_ids=x, use_cache=False)
    write(out_dir, 32, "logits", out.logits[0].float())
    for h in hooks:
        h.remove()
    print("dumped", len(os.listdir(out_dir)), "files")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "logits":
        mode_logits(sys.argv[2], sys.argv[3], sys.argv[4])
    elif mode == "dump":
        mode_dump(sys.argv[2], sys.argv[3], [int(a) for a in sys.argv[4:]])
    else:
        raise SystemExit(__doc__)
