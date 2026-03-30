from groq import Groq

class RAGEvaluator:
    def __init__(self, api_key):
        self.client = Groq(api_key=api_key)
        self.model = "llama-3.3-70b-versatile"

    def evaluate(self, question, context, answer):
        """
        Evaluates the generated answer against the retrieved context.
        Returns a structured report on Faithfulness and Relevancy.
        """
        eval_prompt = f"""
        ### ROLE
        You are a strict Quality Assurance Auditor for a RAG (Retrieval-Augmented Generation) system.
        
        ### INPUTS
        - **Context from Document:** {context}
        - **User Question:** {question}
        - **Generated Answer:** {answer}
        
        ### TASK
        Evaluate the answer based on the context. Provide a score (1-5) and a brief reason for:
        1. **Faithfulness**: Is the answer derived ONLY from the context? (Look for hallucinations).
        2. **Relevancy**: Does the answer directly address the user's question?
        
        ### FORMAT
        Return the evaluation in this exact format:
        **Faithfulness Score:** [X]/5
        *Reason:* [Brief explanation]
        
        **Relevancy Score:** [X]/5
        *Reason:* [Brief explanation]
        """

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a professional AI Auditor."},
                    {"role": "user", "content": eval_prompt}
                ],
                temperature=0, # Keep evaluation consistent
                stream=False
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"Evaluation Error: {str(e)}"