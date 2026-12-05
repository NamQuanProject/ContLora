from cl_trainer_inflora import InfLoRATrainer
from transformers import Seq2SeqTrainer
from conifer import lora_mode


class ConiferTrainer(InfLoRATrainer):
    """InfLoRA's training loop, unchanged (only lora_B is trainable with a shared frozen A).

    During routed prediction (`conifer_router` set by conifer.predict_stage), every batch first computes its
    per-example adapters M(z) from the frozen features, then generates with them.  Training and the dev
    evaluations used for early stopping run with the task's own adapter, exactly as for the baselines.
    """

    conifer_router = None

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        inputs = dict(inputs)
        extra = {k: inputs.pop(k) for k in list(inputs) if k.startswith("conifer_")}
        if self.conifer_router is None:
            return Seq2SeqTrainer.prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=ignore_keys)
        dev = self.args.device
        ids = extra.get("conifer_router_input_ids", inputs["input_ids"]).to(dev)
        mask = extra.get("conifer_router_attention_mask", inputs["attention_mask"]).to(dev)
        task_ids = extra.get("conifer_task_ids")
        M = self.conifer_router.adapters_for(self.model, ids, mask, task_ids)
        with lora_mode("routed", M):
            # Use the library's generation path: it forwards attention masks, removes
            # teacher-forced decoder inputs, and honors max_new_tokens/num_beams.
            return Seq2SeqTrainer.prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=ignore_keys)
