import argparse
import soundfile as sf
import torch
from omnivoice import OmniVoice
import os

def main():
    parser = argparse.ArgumentParser(description="OmniVoice Voice Cloning Script")
    parser.add_argument("--text", type=str, required=True, help="Text to synthesize")
    parser.add_argument("--ref_audio", type=str, required=True, help="Path to reference audio file (3-10s recommended)")
    parser.add_argument("--ref_text", type=str, default=None, help="Transcription of the reference audio (optional, will auto-transcribe if not provided)")
    parser.add_argument("--output", type=str, default="output.wav", help="Path to save the generated audio")
    parser.add_argument("--device", type=str, default="mps" if torch.backends.mps.is_available() else "cpu", help="Device to use (cuda:0, mps, cpu)")
    
    args = parser.parse_args()

    print(f"Loading OmniVoice model on {args.device}...")
    # Using bfloat16 for efficiency, but torch.float16 is also common. 
    # MPS supports float16 well.
    model = OmniVoice.from_pretrained(
        "k2-fsa/OmniVoice",
        device_map=args.device,
        dtype=torch.float16 if args.device != "cpu" else torch.float32
    )

    print(f"Generating audio for text: '{args.text}'")
    print(f"Using reference audio: {args.ref_audio}")
    
    if args.ref_text:
        print(f"Using reference text: {args.ref_text}")
    else:
        print("Reference text not provided, using auto-transcription (Whisper)...")

    # Generate audio
    # audio is a list of `np.ndarray` with shape (T,) at 24 kHz.
    audio = model.generate(
        text=args.text,
        ref_audio=args.ref_audio,
        ref_text=args.ref_text,
    )

    # Save to file
    sf.write(args.output, audio[0], 24000)
    print(f"Success! Audio saved to {args.output}")

if __name__ == "__main__":
    main()
