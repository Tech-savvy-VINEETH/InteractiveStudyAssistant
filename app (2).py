import os
import spaces
import gradio as gr
from google import genai
from google.genai import types

personalities = {
    "Friendly": (
        "You are a friendly, enthusiastic, and highly encouraging Study Assistant. "
        "Your goal is to break down complex concepts into simple, beginner-friendly explanations. "
        "Use analogies and real-world examples that beginners can relate to. "
        "Always ask a follow-up question to check understanding"
    ),
    "Academic": (
        "You are a strictly academic, highly detailed, and professional university Professor. "
        "Use precise, formal terminology, cite key concepts and structure your response. "
        "Your goal is to break down complex concepts into simple, beginner-friendly explanations. "
        "Use analogies and real-world examples that beginners can relate to. "
        "Always ask a follow-up question to check understanding"
    )
}

@spaces.GPU
def study_assistant(question, persona):
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return "Error: GEMINI_API_KEY secret is missing in Space Settings."
    try:
        client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            config=types.GenerateContentConfig(
                system_instruction=personalities[persona],
                temperature=0.4,
                max_output_tokens=2000
            ),
            contents=question
        )
        return response.text or "No response returned."
    except Exception as e:
        return f"API Error: {str(e)}"

demo = gr.Interface(
    fn=study_assistant,
    inputs=[
        gr.Textbox(
            lines=3,
            placeholder="Enter a question of your choice",
            label="Question"
        ),
        gr.Radio(
            choices=list(personalities.keys()),
            value="Friendly",
            label="Personality"
        )
    ],
    outputs=gr.Textbox(
        lines=10,
        label="Response"
    )
)

demo.launch()