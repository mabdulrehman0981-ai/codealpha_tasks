
import gradio as gr
from translation_tool import translate_text, LANGUAGES
from faq_chatbot import FAQChatbot, load_faqs
from music_generator import train_from_uploaded_midis, generate_midi, model_status

faq_bot = FAQChatbot(load_faqs())

def ask_faq(message, history):
    answer, score = faq_bot.answer(message)
    if score < 0.12:
        answer = "I could not find a close answer in my FAQ knowledge base. Please try rephrasing your question."
    return answer

def run_translation(text, source, target):
    return translate_text(text, source, target)

def train_music(files):
    if not files:
        return "Please upload one or more .mid or .midi files first."
    try:
        return train_from_uploaded_midis(files)
    except Exception as exc:
        return f"Training failed: {exc}"

def create_music(seed, length, temperature):
    try:
        return generate_midi(seed, int(length), float(temperature))
    except Exception as exc:
        raise gr.Error(str(exc))

with gr.Blocks(title="CodeAlpha | AI Projects", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        "# CodeAlpha — Artificial Intelligence Projects\n"
        "Three internship tasks in one easy-to-use Gradio application."
    )

    with gr.Tabs():
        with gr.Tab("1 · Language Translation"):
            gr.Markdown("Enter text, choose languages, and translate using a translation API.")
            with gr.Row():
                source = gr.Dropdown(
                    choices=[("Auto detect", "auto")] + [(name, code) for name, code in LANGUAGES.items()],
                    value="auto", label="Source language"
                )
                target = gr.Dropdown(
                    choices=[(name, code) for name, code in LANGUAGES.items()],
                    value="ur", label="Target language"
                )
            input_text = gr.Textbox(lines=5, label="Text to translate", placeholder="Type or paste your text here...")
            translate_btn = gr.Button("Translate", variant="primary")
            translated = gr.Textbox(lines=5, label="Translated text")
            translate_btn.click(run_translation, [input_text, source, target], translated)
            gr.Markdown(
                "**API setup:** Set `LIBRETRANSLATE_URL` (and optionally `LIBRETRANSLATE_API_KEY`) "
                "or set `GOOGLE_TRANSLATE_API_KEY` in your `.env` file. See README."
            )

        with gr.Tab("2 · FAQ Chatbot"):
            gr.Markdown(
                "Ask a question about the sample product-support FAQs. "
                "The chatbot cleans and tokenizes text with NLTK, then uses TF-IDF and cosine similarity."
            )
            chatbot = gr.ChatInterface(
                fn=ask_faq,
                title="FAQ Assistant",
                description="Ask about account, payment, delivery, returns, or support."
            )
            gr.Markdown("You can edit or add question/answer pairs in `data/faqs.json`.")

        with gr.Tab("3 · AI Music Generation"):
            gr.Markdown(
                "Upload MIDI files to train an LSTM model. After training, generate a new MIDI sequence."
            )
            status = gr.Markdown("**Model status:** " + model_status())
            midi_files = gr.File(
                label="Training MIDI dataset (.mid / .midi)",
                file_count="multiple",
                file_types=[".mid", ".midi"],
                type="filepath"
            )
            train_btn = gr.Button("Train LSTM model", variant="primary")
            training_output = gr.Textbox(lines=5, label="Training result")
            train_btn.click(train_music, midi_files, training_output)
            seed = gr.Textbox(
                label="Starting notes (optional, comma-separated MIDI pitch numbers)",
                placeholder="60, 62, 64, 67, 65"
            )
            with gr.Row():
                sequence_length = gr.Slider(20, 200, value=80, step=10, label="Number of generated notes")
                temperature = gr.Slider(0.2, 1.5, value=0.8, step=0.1, label="Creativity (temperature)")
            generate_btn = gr.Button("Generate MIDI", variant="primary")
            midi_output = gr.File(label="Generated MIDI file")
            generate_btn.click(
                create_music, [seed, sequence_length, temperature], midi_output
            )
            gr.Markdown(
                "**Note:** Music generation requires MIDI training files and the optional "
                "`music21` and TensorFlow dependencies. The model is trained locally; no pretrained "
                "model or dataset is silently substituted."
            )

    gr.Markdown("---\n**CodeAlpha Internship · Tasks 1, 2 and 3**")

if __name__ == "__main__":
    demo.launch()
