import sys
from llama_cpp import Llama

print("Loading Llama 3.1 8B Model... (First time may take a moment to download)...")

# Use from_pretrained to pull the high-performance 8B model automatically
llm = Llama.from_pretrained(
    repo_id="lmstudio-community/Meta-Llama-3.1-8B-Instruct-GGUF",
    filename="Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
    n_ctx=2048,
    n_threads=4,          # Match this to your server's physical CPU cores
    chat_format="llama-3" # Switched to Llama-3 token formatting template
)

# Your permanent system prompt persona
# Update your system prompt block to force Devnagari Hindi
messages = [
    {
        "role": "system",
        "content": (
            "You are a helpful AI assistant. The user's name is Satwik. "
            "CRITICAL: You must answer ONLY in pure Hindi language using the Devanagari script (e.g., 'मैं एक एआई असिस्टेंट हूं।'). "
            "Never use the Latin/Roman alphabet or Hinglish in your response. "
            "Keep your answers natural, supportive, and brief (under 2 sentences max)."
        )
    }
]

print("\n==================================================")
print("🚀 Llama 3.1 8B Chatbot Initialized!")
print("Type 'exit' or 'quit' to close the chat.")
print("==================================================\n")

while True:
    try:
        user_input = input("\nUser: ").strip()
        if not user_input:
            continue
        if user_input.lower() in ['exit', 'quit']:
            print("AI: Alvida! Phir milenge.")
            break
            
        messages.append({"role": "user", "content": user_input})
        print("AI: ", end="", flush=True)
        
        # Generation with anti-repetition guards
        # Optimized generation for 8B model on a CPU server
        response_stream = llm.create_chat_completion(
            messages=messages,
            temperature=0.4,         # Lowered temperature makes the logic strict and highly focused
            repeat_penalty=1.25,     # Prevents copying template phrases
            presence_penalty=0.6,    # Forces it to introduce new contextually relevant words
            max_tokens=80,           # Slightly shorter output cap keeps token math snappy
            stream=True
        )
        
        full_response = ""
        for chunk in response_stream:
            if "content" in chunk["choices"][0]["delta"]:
                token = chunk["choices"][0]["delta"]["content"]
                print(token, end="", flush=True)
                full_response += token
        print()
        
        messages.append({"role": "assistant", "content": full_response})
        
        # Keep context clean
        if len(messages) > 11: 
            messages = [messages[0]] + messages[-10:]

    except KeyboardInterrupt:
        print("\nAI: Alvida!")
        break