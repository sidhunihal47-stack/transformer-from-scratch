
import torch
from tokenizers import Tokenizer

from config import get_config, latest_weights_file_path
from main import build_transformer
from dataset import causal_mask


def main():

    config = get_config()

    # Select device
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # Load tokenizers
    tokenizer_src = Tokenizer.from_file(
        config["tokenizer_file"].format(config["lang_src"])
    )

    tokenizer_tgt = Tokenizer.from_file(
        config["tokenizer_file"].format(config["lang_tgt"])
    )

    # Build model
    model = build_transformer(
        tokenizer_src.get_vocab_size(),
        tokenizer_tgt.get_vocab_size(),
        config["seq_len"],
        config["seq_len"],
        d_model=config["d_model"]
    ).to(device)

    # Load latest checkpoint
    model_path = latest_weights_file_path(config)

    if model_path is None:
        raise FileNotFoundError("No trained checkpoint found!")

    checkpoint = torch.load(model_path, map_location=device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print(f"Loaded checkpoint: {model_path}")
    print(f"Device: {device}")

    # Special tokens
    sos_idx = tokenizer_tgt.token_to_id("[SOS]")
    eos_idx = tokenizer_tgt.token_to_id("[EOS]")
    pad_idx = tokenizer_src.token_to_id("[PAD]")

    def translate(sentence):

        with torch.no_grad():

            # Tokenize source sentence
            tokens = tokenizer_src.encode(sentence).ids

            # Reserve space for SOS and EOS
            tokens = tokens[:config["seq_len"] - 2]

            # Add special tokens
            tokens = [tokenizer_src.token_to_id("[SOS]")] + tokens
            tokens.append(tokenizer_src.token_to_id("[EOS]"))

            # Padding
            tokens += [pad_idx] * (config["seq_len"] - len(tokens))

            source = torch.tensor(
                [tokens], dtype=torch.long
            ).to(device)

            source_mask = (
                (source != pad_idx)
                .unsqueeze(1)
                .unsqueeze(1)
            )

            # Encoder
            encoder_output = model.encode(source, source_mask)

            # Start decoder with SOS
            decoder_input = torch.tensor(
                [[sos_idx]], dtype=torch.long
            ).to(device)

            # Greedy decoding
            while decoder_input.size(1) < config["seq_len"]:

                decoder_mask = causal_mask(
                    decoder_input.size(1)
                ).to(device)

                decoder_output = model.decode(
                    encoder_output,
                    source_mask,
                    decoder_input,
                    decoder_mask
                )

                probabilities = model.project(
                    decoder_output[:, -1]
                )

                next_token = probabilities.argmax(dim=-1).item()

                decoder_input = torch.cat(
                    [
                        decoder_input,
                        torch.tensor([[next_token]], device=device)
                    ],
                    dim=1
                )

                if next_token == eos_idx:
                    break

            # Decode generated tokens
            result = tokenizer_tgt.decode(
                decoder_input[0].tolist(),
                skip_special_tokens=True
            )

            return result

    # Interactive testing
    print("\nEnglish to Italian Translator")
    print("Type 'exit' to quit.\n")

    while True:

        sentence = input("English: ")

        if sentence.lower() == "exit":
            break

        translation = translate(sentence)

        print("Italian:", translation)
        print()


if __name__ == "__main__":
    main()
