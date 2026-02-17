from typing import Dict
from .llm_backend import LLMBackend


class PromptCompare:
    def __init__(self, llm: LLMBackend):
        self.llm = llm

    def compare(self, text: str) -> Dict[str, str]:
        # Static template prompt
        template_prompt = (
            "Summarise the following behavioural log focusing on key behaviours, intents, and suggested goals:\n\n" + text
        )

        # Few-shot prompt with two short examples
        few_shot = (
            "You are a concise assistant. For each input produce a short summary and classify the main goal.\n\n"
            "Example 1:\nInput: Alice consistently misses deadlines but volunteers for mentorship.\nSummary: Alice struggles with time management but seeks growth.\nGoal: Improve time management.\n\n"
            "Example 2:\nInput: Bob takes initiative and implements small automation that speeds up the team.\nSummary: Bob proactively improves workflows.\nGoal: Scale and document automation.\n\n"
            f"Now analyze:\nInput: {text}"
        )

        out_template = self.llm.chat_llm(template_prompt)
        out_few_shot = self.llm.chat_llm(few_shot)
        return {"template": out_template, "few_shot": out_few_shot}
