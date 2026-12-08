from .engine import run
from .loader import load_model
from .tokenizer import load_tokenizer

def main():
    model = load_model()
    tokenizer = load_tokenizer()

    prompt = "Which country is Paris a capital of?"
    print(run(prompt, model, tokenizer))


if __name__=="__main__":
    main()
