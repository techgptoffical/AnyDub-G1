"""Projection microbenchmark on Maya backbone shapes, using synthetic tensors."""
import argparse
import json
from pathlib import Path
import statistics

import torch
from torch.nn import functional as F


def to_fp8(x):
    scale = x.abs().amax().float().clamp_min(1e-6) / torch.finfo(torch.float8_e4m3fn).max
    return (x.float()/scale).to(torch.float8_e4m3fn), scale


def milliseconds(operation, repeats):
    for _ in range(12):
        operation()
    torch.cuda.synchronize()
    first = torch.cuda.Event(enable_timing=True)
    last = torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(3):
        first.record()
        for _ in range(repeats):
            operation()
        last.record()
        last.synchronize()
        times.append(first.elapsed_time(last)/repeats)
    return statistics.median(times)


@torch.inference_mode()
def trial(name, in_features, out_features, rows):
    weight = torch.randn(out_features,in_features,device="cuda",dtype=torch.bfloat16)
    x = torch.randn(rows,in_features,device="cuda",dtype=torch.bfloat16)
    encoded, wscale = to_fp8(weight)

    def bf16():
        return F.linear(x,weight)

    def fp8():
        x8, xscale = to_fp8(F.pad(x,(0,0,0,max(0,16-rows))))
        result = torch._scaled_mm(x8,encoded.t(),scale_a=xscale,scale_b=wscale,out_dtype=torch.bfloat16)
        return result[:rows]

    ref, out = bf16().float(), fp8().float()
    return dict(name=name,shape=[rows,in_features,out_features],
                bf16_weight_bytes=weight.numel()*weight.element_size(),
                fp8_weight_bytes=encoded.numel()*encoded.element_size()+wscale.element_size(),
                bf16_ms=milliseconds(bf16,60),fp8_ms=milliseconds(fp8,60),
                relative_l2=(torch.linalg.vector_norm(out-ref)/torch.linalg.vector_norm(ref)).item())


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    torch.manual_seed(280)
    record = dict(device=torch.cuda.get_device_name(),torch=torch.__version__,
                  method="Synthetic BF16 versus dynamic per-tensor FP8 activation and stored FP8 weights",results=[])
    try:
        for projection,out_features,in_features in (("qkv",4096,2048),("gate-up",12288,2048),("down",2048,6144)):
            for size in (1,64):
                record["results"].append(trial(projection,in_features,out_features,size))
    except Exception as ex:
        record["failure"] = repr(ex)
        raise
    finally:
        with args.output.open("x",encoding="utf-8") as f:
            json.dump(record,f,indent=2)
