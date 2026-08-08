import os
import sys
import json
import time

# Add src folder to Python path
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from infer import load_inference_pipeline, predict

def run_terminal_app():
    """
    Beginner-Friendly Terminal CLI Application.
    (100% Terminal-based, no web server or browser required).
    """
    print("=" * 65)
    print("      🤖 OFFLINE COMMAND UNDERSTANDING SLM (TERMINAL DEMO) 🤖")
    print("=" * 65)
    print("Initializing offline model and vocabulary...")
    
    start_time = time.time()
    try:
        model, vocab, device = load_inference_pipeline()
        load_time = time.time() - start_time
        print(f"Model loaded successfully in {load_time:.2f} seconds.")
        print(f"Running on Device: {device} | Vocab size: {len(vocab.idx_to_token)}")
        print("Ready for inputs! Type your query below.")
        print("Type 'exit' or 'quit' to stop.")
        print("-" * 65)
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Please make sure model.pt and vocab.json exist in the models/ folder.")
        sys.exit(1)
        
    while True:
        try:
            user_input = input("\nQuery > ")
        except (KeyboardInterrupt, EOFError):
            print("\nExiting application.")
            break
            
        if user_input.strip().lower() in ("exit", "quit"):
            print("Exiting application.")
            break
            
        if not user_input.strip():
            continue
            
        start_eval = time.time()
        result = predict(user_input, model, vocab, device)
        latency_ms = (time.time() - start_eval) * 1000.0
        
        print(f"\nResponse (parsed in {latency_ms:.2f} ms, 100% offline):")
        print(json.dumps(result, indent=2, ensure_ascii=False))
        print("-" * 65)

if __name__ == "__main__":
    run_terminal_app()
