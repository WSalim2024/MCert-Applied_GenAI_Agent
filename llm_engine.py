from transformers import pipeline
from datetime import datetime  # <--- This is the critical new import!


class LLMEngine:
    def __init__(self):
        # Initialize the model.
        print("Loading Model... please wait.")
        self.generator = pipeline("text2text-generation", model="google/flan-t5-small")

    def generate_text(self, prompt, max_length=100, **kwargs):
        """
        Generates text with an explicit instruction to force continuation.
        """
        input_text = f"continue the story: {prompt}"

        default_args = {
            "max_new_tokens": max_length,
            "repetition_penalty": 1.3,
            "no_repeat_ngram_size": 3,
            "do_sample": True,
            "early_stopping": True
        }

        default_args.update(kwargs)

        return self.generator(input_text, **default_args)[0]['generated_text']

    def summarize_text(self, text):
        """Summarization task"""
        input_text = f"summarize: {text}"
        return self.generator(input_text, max_new_tokens=150, repetition_penalty=1.2)[0]['generated_text']

    def answer_question(self, context, question):
        """Q&A task"""
        input_text = f"question: {question} context: {context}"
        return self.generator(input_text, max_new_tokens=100)[0]['generated_text']

    def chat_response(self, new_input):
        """Basic Conversation Logic with Time Awareness"""
        # 1. Get the real date from your computer
        current_date = datetime.now().strftime("%Y-%m-%d")

        # 2. Inject the date into the prompt explicitly
        # We tell the model: "Here is the context: Today is [Date]. Now answer the user."
        input_text = (f"context: Today is {current_date}. "
                      f"question: {new_input}")

        # Note: We use 'question' format because flan-t5 is better at Q&A than chat.
        return self.generator(input_text, max_new_tokens=100)[0]['generated_text']