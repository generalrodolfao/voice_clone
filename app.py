import gradio as gr
import torch
import soundfile as sf
from omnivoice import OmniVoice
import numpy as np
import os
import pickle
from datetime import datetime

# Configuração do dispositivo
device = "mps" if torch.backends.mps.is_available() else "cpu"
dtype = torch.float16 if device != "cpu" else torch.float32

# Pasta para salvar vozes extraídas
CACHE_DIR = "voice_cache"
os.makedirs(CACHE_DIR, exist_ok=True)

print(f"🚀 Carregando OmniVoice no dispositivo: {device}...")
model = OmniVoice.from_pretrained(
    "k2-fsa/OmniVoice",
    device_map=device,
    dtype=dtype
)

def get_saved_voices():
    voices = [f.replace(".pkl", "") for f in os.listdir(CACHE_DIR) if f.endswith(".pkl")]
    return sorted(voices)

def extract_and_save_voice(voice_name, ref_audio, ref_text):
    if not voice_name or not ref_audio:
        return "Erro: Nome da voz e áudio de referência são obrigatórios."
    
    try:
        print(f"\n--- Extraindo Voz: {voice_name} ---")
        
        # O OmniVoice.generate() pode aceitar ref_audio e ref_text.
        # Para "salvar" a voz, vamos guardar o par (audio, texto) ou processar 
        # internamente se o modelo expusesse os embeddings. 
        # Como o OmniVoice abstrai a extração no .generate(), vamos salvar
        # os metadados necessários para reuso rápido.
        
        voice_data = {
            "name": voice_name,
            "ref_audio_path": ref_audio,
            "ref_text": ref_text if ref_text.strip() else None,
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        
        file_path = os.path.join(CACHE_DIR, f"{voice_name}.pkl")
        with open(file_path, "wb") as f:
            pickle.dump(voice_data, f)
            
        return f"Voz '{voice_name}' salva com sucesso em {voice_data['created_at']}!"
    except Exception as e:
        return f"Erro ao salvar voz: {str(e)}"

def generate_with_voice(text, voice_selection):
    if not text or not voice_selection:
        return None, None, "Erro: Texto e voz selecionada são necessários."
    
    try:
        print(f"\n--- Gerando com Voz Salva: {voice_selection} ---")
        
        file_path = os.path.join(CACHE_DIR, f"{voice_selection}.pkl")
        with open(file_path, "rb") as f:
            voice_data = pickle.load(f)
            
        print(f"Usando referência: {voice_data['ref_audio_path']}")
        
        # Gerar áudio usando os dados do cache
        # Parâmetros de controle de geração:
        # cfg_scale: 2.0 (Equilíbrio entre fidelidade à voz e fluidez do texto)
        # num_step: 32 (Passos de difusão para alta qualidade)
        # speed: 1.0 (Velocidade normal)
        audio_list = model.generate(
            text=text,
            ref_audio=voice_data['ref_audio_path'],
            ref_text=voice_data['ref_text'],
            cfg_scale=2.0,
            num_step=32,
            speed=1.0
        )
        
        generated_audio = audio_list[0]
        
        # Normalização
        max_val = np.abs(generated_audio).max()
        if max_val > 0:
            generated_audio = generated_audio / max_val * 0.9
        
        generated_audio = generated_audio.astype(np.float32)
        output_path = f"result_{voice_selection}.wav"
        sf.write(output_path, generated_audio, 24000)
        
        return (24000, generated_audio), output_path, f"Sucesso! Gerado com a voz '{voice_selection}'"
    except Exception as e:
        return None, None, f"Erro na geração: {str(e)}"

def refresh_voices():
    return gr.Dropdown(choices=get_saved_voices())

# Interface Gradio
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🎙️ OmniVoice Pro: Clonagem com Cache de Voz")
    
    with gr.Tabs():
        # ABA 1: EXTRAÇÃO E SALVAMENTO
        with gr.TabItem("1. Salvar Nova Voz"):
            with gr.Row():
                with gr.Column():
                    new_voice_name = gr.Textbox(label="Nome da Voz (ex: MinhaVoz, Locutor_A)", placeholder="Dê um nome para esta voz...")
                    new_ref_audio = gr.Audio(label="Áudio de Referência", type="filepath")
                    new_ref_text = gr.Textbox(label="Transcrição (Opcional)", placeholder="Deixe em branco para auto-transcrição")
                    save_btn = gr.Button("💾 Extrair e Salvar Voz", variant="primary")
                with gr.Column():
                    save_status = gr.Textbox(label="Status do Salvamento", interactive=False)
        
        # ABA 2: GERAÇÃO RÁPIDA
        with gr.TabItem("2. Gerar com Voz Salva"):
            with gr.Row():
                with gr.Column():
                    voice_dropdown = gr.Dropdown(label="Escolha uma Voz Salva", choices=get_saved_voices())
                    refresh_btn = gr.Button("🔄 Atualizar Lista", size="sm")
                    gen_text = gr.Textbox(label="Texto para Falar", lines=5, placeholder="O que esta voz deve dizer?")
                    gen_btn = gr.Button("🚀 Gerar Áudio", variant="primary")
                with gr.Column():
                    audio_out = gr.Audio(label="Áudio Gerado")
                    file_out = gr.File(label="Baixar Arquivo")
                    gen_status = gr.Textbox(label="Status da Geração", interactive=False)

    # Eventos
    save_btn.click(
        fn=extract_and_save_voice,
        inputs=[new_voice_name, new_ref_audio, new_ref_text],
        outputs=save_status
    ).then(fn=refresh_voices, outputs=voice_dropdown)
    
    refresh_btn.click(fn=refresh_voices, outputs=voice_dropdown)
    
    gen_btn.click(
        fn=generate_with_voice,
        inputs=[gen_text, voice_dropdown],
        outputs=[audio_out, file_out, gen_status]
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=8001)
