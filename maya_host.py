"""Run Maya's local server with an explicit single-seat graph budget."""
import argparse
import logging

from aiohttp import web
from maya3.api import Maya3TTS
from maya3.server import Maya3Server


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--capacity", type=int, required=True)
    parser.add_argument("--inline-rows", type=int, required=True)
    parser.add_argument("--depth-dtype", choices=("fp16", "bf16", "fp32"))
    parser.add_argument("--queue-deadline-ms", type=float, default=2000,
                        help="reject a line if no audio starts within this time (raise to measure under load)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    log = logging.getLogger(__name__)

    def load():
        import torch
        config = dict(max_seats=1, capacity=args.capacity, max_inline_rows=args.inline_rows)
        if args.depth_dtype:
            config["depth_dtype"] = args.depth_dtype
        engine = Maya3TTS.from_pretrained("maya-research/maya2-native", **config)
        reserved_before = torch.cuda.memory_reserved()
        torch.cuda.empty_cache()
        log.info("CUDA allocated %.0f MiB, reserved %.0f MiB (was %.0f MiB), peak reserved %.0f MiB",
                 torch.cuda.memory_allocated()/2**20, torch.cuda.memory_reserved()/2**20, reserved_before/2**20,
                 torch.cuda.max_memory_reserved()/2**20)
        return engine

    server = Maya3Server(loader=load, max_pending=1, queue_deadline_ms=args.queue_deadline_ms)
    web.run_app(server.app(), host="127.0.0.1", port=args.port, access_log=None,
                handler_cancellation=True, print=lambda message: log.info(message))


if __name__ == "__main__":
    main()
