"""Backends for the decision models that do not ship a transformers remote-code class.

Every backend has the same interface as ``run_decision.Nemotron``: ``model`` (the module LoRA is added to),
``encode(transcript)`` and ``logits(inputs)``, which returns the two option logits in (non-depressed, depressed)
order after the model's released temperature, with gradients when they are enabled. ``verify`` compares this
single full pass with the released runtime and returns the largest probability difference.

Models larger than one GPU are split layer by layer over the visible GPUs. The released runtimes are imported from
PYTHONPATH: ``qev`` (OneJev with the Gemma-capable serve.patch), ``strands_decider``, ``pplx_decider``.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

from experiments.decision_models.run_decision import option_index

GOLDEN_MAX_TOKENS = 6000


def placement() -> str | dict:
    import torch
    return "balanced" if torch.cuda.device_count() > 1 else {"": 0}


def max_probability_gap(a, b) -> float:
    return max(abs(float(x) - float(y)) for x, y in zip(a, b, strict=True))


class OneJev:
    """Elephant-1 (Qwen3.5) and Bison-1 (Gemma 4): block-bidirectional attention, LM-head logits of the letters."""

    def __init__(self, path: str, build_request):
        import torch
        import transformers
        from qev import engine, readout
        self.torch, self.engine, self.ro, self.build_request = torch, engine, readout, build_request
        config = transformers.AutoConfig.from_pretrained(path)
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(path)
        self.readout_config = readout.ReadoutConfig.load(path)
        if self.readout_config.attention != "noncausal" or self.readout_config.readout != "slot_lm":
            raise RuntimeError(f"Unexpected readout {self.readout_config}")
        cls, config = engine.text_lm(transformers, config)
        self.model, info = cls.from_pretrained(path, config=config, dtype=torch.bfloat16, device_map=placement(),
                                               output_loading_info=True, **engine.load_kwargs(config.model_type))
        if info["missing_keys"]:
            raise RuntimeError(f"Missing weights: {sorted(info['missing_keys'])[:5]}")
        self.model.eval()
        # The released engine, without its own loader: it renders prompts and serves as the reference in verify().
        e = engine.DecisionEngine.__new__(engine.DecisionEngine)
        e.model_path, e.model, e.tokenizer = path, self.model, self.tokenizer
        e.device, e.torch_dtype, e.style = self.model.get_input_embeddings().weight.device, torch.bfloat16, engine.DEFAULT_STYLE
        e._upcast_head(torch.float32)
        e.template_kwargs = engine.template_kwargs(config.model_type)
        e.slot_ids = e._verify_slots()
        e.readout = readout.Readout.attach(self.model, self.readout_config, slot_ids=e.slot_ids, device=e.device)
        self.reference, self.device = e, e.device
        calibration = Path(path) / "calibration.json"
        self.temperature = 1.0
        if calibration.exists():
            self.temperature = engine.Calibration.load(calibration).temperature("choice", 2)

    def _rendered(self, transcript: str):
        from qev.schema import SystemOneRequest
        request = SystemOneRequest(**self.build_request(transcript))
        ((qid, question),) = request.questions.items()
        rendered = self.engine.render_question(qid, question, style=self.reference.style)
        self.pick = option_index(rendered.labels)
        return request.state, rendered

    def encode(self, transcript: str) -> dict:
        state, rendered = self._rendered(transcript)
        prefix, (suffix,), _ = self.reference._split(state, [rendered])
        return {"input_ids": self.torch.tensor([prefix + suffix], device=self.device), "prefix": len(prefix)}

    def logits(self, inputs: dict):
        ids, n = inputs["input_ids"], inputs["input_ids"].shape[1]
        with self.ro.blocks(self.ro.block_ids([inputs["prefix"]], [n], n, self.device)):
            out = self.model(input_ids=ids, attention_mask=self.torch.ones_like(ids), use_cache=False, logits_to_keep=1)
        return out.logits[0, -1][[self.reference.slot_ids[i] for i in self.pick]].float() / self.temperature

    def verify(self, transcripts: list[str]) -> dict:
        gaps = []
        for t in transcripts:
            state, rendered = self._rendered(t)
            (ref,) = self.reference._run_sequential(state, [rendered])
            want = (self.torch.tensor([ref.logits[i] for i in self.pick]) / self.temperature).softmax(-1)
            with self.torch.inference_mode():
                got = self.logits(self.encode(t)).softmax(-1)
            gaps.append(max_probability_gap(got, want))
        return {"against": "released engine, cached state then question", "n": len(gaps), "max_probability_gap": max(gaps)}


class Strands:
    """Strands Decider v2: the state sees itself in both directions, a separate readout over the answer codes."""

    def __init__(self, path: str, build_request):
        import torch
        from strands_decider import core
        from strands_decider.backends import transformers as backend
        self.torch, self.core, self.build_request, self.path = torch, core, build_request, Path(path)
        self.config = core.DecisionConfig.load(path)
        self.tokenizer = core.load_tokenizer(path)
        self.split = backend.StateSplit
        self.runtime = backend.load_backend(path, device="cuda", device_map=placement(), reuse_state=False)
        self.model, self.device = self.runtime.model, self.runtime.device
        self.weight = torch.from_numpy(core.load_readout(path)).to(torch.bfloat16)

    def encode(self, transcript: str) -> dict:
        request = self.core.Request.model_validate(self.build_request(transcript))
        (q,) = self.core.render(request, self.tokenizer, max_length=self.config.max_length_validated).questions.values()
        return {"input_ids": self.torch.tensor([q.state_ids + q.question_ids], device=self.device),
                "state": len(q.state_ids), "options": 2, "pick": option_index(q.options)}

    def logits(self, inputs: dict):
        ids = inputs["input_ids"]
        positions = self.torch.arange(ids.shape[1], device=self.device).view(1, -1)
        hidden = self.runtime._decode(ids, self.split(inputs["state"]), positions)[0, -1]
        z = (self.weight[:inputs["options"]].to(hidden.device) @ hidden.to(self.torch.bfloat16)).float()
        cap = self.config.final_logit_softcapping
        z = self.torch.tanh(z / cap) * cap / self.config.temperature
        return z[inputs["pick"]] if "pick" in inputs else z

    def verify(self, transcripts: list[str]) -> dict:
        """The checkpoint's own golden vectors: text-only yes/no and other questions, up to 60 of them."""
        gaps, flips = [], 0
        for line in (self.path / "golden_vectors.jsonl").read_text().splitlines():
            g = json.loads(line)
            if g["images"] or len(g["state_ids"]) > GOLDEN_MAX_TOKENS:
                continue
            for q in g["questions"].values():
                inputs = {"input_ids": self.torch.tensor([g["state_ids"] + q["question_ids"]], device=self.device),
                          "state": len(g["state_ids"]), "options": len(q["codes"])}
                with self.torch.inference_mode():
                    got = self.logits(inputs).softmax(-1).tolist()
                gaps.append(max_probability_gap(got, q["probabilities"]))
                flips += got.index(max(got)) != q["probabilities"].index(max(q["probabilities"]))
            if len(gaps) >= 60:
                break
        return {"against": "golden_vectors.jsonl of the checkpoint", "n": len(gaps), "top_option_changes": flips,
                "max_probability_gap": max(gaps), "mean_probability_gap": sum(gaps) / len(gaps)}


class Pplx:
    """pplx-decider v1.3 (Qwen3.8-27B): non-causal full-attention layers, a separate readout at the last marker."""

    def __init__(self, path: str, build_request):
        import torch
        from pplx_decider import model as pm
        from pplx_decider import protocol
        from safetensors.torch import load_file
        from transformers import AutoProcessor
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model
        self.torch, self.protocol, self.build_request = torch, protocol, build_request
        root = Path(path)
        config = protocol.load_json(root / "decision_config.json")
        if protocol.load_json(root / "joint_config.json") != protocol.PROTOCOL \
                or config["attention_mode"] != "noncausal_full_attention":
            raise RuntimeError("Unexpected pplx protocol")
        self.temperature = float(config["temperature"])
        torch.backends.cuda.enable_cudnn_sdp(False)  # the released runtime's kernel choice
        processor = AutoProcessor.from_pretrained(path)
        processor.tokenizer.padding_side = "left"
        self.encoder = protocol.Encoder(processor, config["codes"])
        self.model, info = Qwen3_5Model.from_pretrained(path, dtype=torch.bfloat16, attn_implementation="sdpa",
                                                        device_map=placement(), output_loading_info=True)
        if info["missing_keys"]:
            raise RuntimeError(f"Missing weights: {sorted(info['missing_keys'])[:5]}")
        self.model.eval()
        self.device = self.model.get_input_embeddings().weight.device
        self.readout = torch.nn.Linear(self.model.config.text_config.hidden_size, protocol.MAX_OPTIONS, bias=False,
                                       dtype=torch.bfloat16)
        self.readout.load_state_dict(load_file(str(root / "readout.safetensors")))
        self.readout.requires_grad_(False).to(self.device)  # a split model returns its output on the input device
        pm.enable_noncausal_full_attention(self.model.language_model)
        # The released Decider, without its own loader, as the reference in verify().
        d = pm.Decider.__new__(pm.Decider)
        d._inference_lock, d.device, d.encoder, d.backbone = threading.RLock(), self.device, self.encoder, self.model
        d.isolation, d.readout = type("NoIsolation", (), {"layout": None})(), self.readout
        self.reference = d

    def _chunk(self, transcript: str):
        (chunk,) = self.encoder.plan(self.build_request(transcript), 32768, "separate")
        if chunk.counts != (2,):
            raise RuntimeError("Expected one question with two options")
        self.pick = option_index(self.protocol.options(self.build_request(transcript)["questions"]["label"])[0])
        return chunk

    def encode(self, transcript: str) -> dict:
        chunk = self._chunk(transcript)
        inputs = {k: v.to(self.device) for k, v in self.protocol.left_pad([chunk], self.encoder.pad_id).items()}
        return {**inputs, "marker": int(chunk.markers[0])}

    def logits(self, inputs: dict):
        kwargs = {k: v for k, v in inputs.items() if k != "marker"}
        hidden = self.model(**kwargs, use_cache=False).last_hidden_state[0, inputs["marker"]]
        return self.readout(hidden)[self.pick].float() / self.temperature

    def verify(self, transcripts: list[str]) -> dict:
        gaps = []
        for t in transcripts:
            ((ref,),) = self.reference.reference_logits([self._chunk(t)])
            want = (self.torch.tensor([float(ref[i]) for i in self.pick]) / self.temperature).softmax(-1)
            with self.torch.inference_mode():
                got = self.logits(self.encode(t)).softmax(-1)
            gaps.append(max_probability_gap(got, want))
        return {"against": "released reference path", "n": len(gaps), "max_probability_gap": max(gaps)}


class Qwen:
    """Qwen3.8-27B with the prompt of its DAIC LoRA runs: the log-probability of each label text after the prompt,
    summed over the label's tokens. The LoRA evaluator averages instead; divide by ``label_tokens`` to compare."""

    def __init__(self, path: str, system: str, question: str, labels, adapter: str | None = None):
        import torch
        from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
        self.torch, self.system, self.question, self.labels = torch, system, question, labels
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model, info = Qwen3_5ForConditionalGeneration.from_pretrained(
            path, dtype=torch.bfloat16, attn_implementation="sdpa", device_map=placement(), output_loading_info=True)
        if info["missing_keys"]:
            raise RuntimeError(f"Missing weights: {sorted(info['missing_keys'])[:5]}")
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()
        self.device = self.model.get_input_embeddings().weight.device

    def prompt(self, transcript: str) -> str:
        user = (f"The transcript of the subject's speech is:\n{transcript}\n\n{self.question}\n"
                f"Answer with exactly one label: {self.labels[1]} or {self.labels[0]}.")
        return self.tokenizer.apply_chat_template(
            [{"role": "system", "content": self.system}, {"role": "user", "content": user}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)

    def encode(self, transcript: str) -> dict:
        text = self.prompt(transcript)
        ids = self.tokenizer(text)["input_ids"]
        full = [self.tokenizer(text + label)["input_ids"] for label in self.labels]
        if any(f[:len(ids)] != ids for f in full):
            raise RuntimeError("A label changes the tokens of the prompt.")
        return {"input_ids": self.torch.tensor([ids], device=self.device), "full": full}

    def logits(self, inputs: dict):
        n, out = inputs["input_ids"].shape[1], []
        for ids in inputs["full"]:
            ids = self.torch.tensor([ids], device=self.device)
            k = ids.shape[1] - n
            z = self.model(input_ids=ids, use_cache=False, logits_to_keep=k + 1).logits[0, :-1].float().log_softmax(-1)
            out.append(z.gather(-1, ids[0, n:, None].to(z.device)).sum())
        return self.torch.stack(out)


BACKENDS = {"onejev": OneJev, "strands": Strands, "pplx": Pplx}
