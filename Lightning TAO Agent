import bittensor as bt
import requests
import time
import os  # <--- THIS IS NEW

class HuggingFaceSmartAgent:
    def __init__(self):
        self.wallet = bt.wallet(name="my_miner", hotkey="default")
        self.subtensor = bt.subtensor(network="test")
        self.axon = bt.axon(wallet=self.wallet, port=8091)
        
        # 🔒 THIS IS THE SAFE WAY (It reads from Render's secret vault, not the code)
        self.hf_api_key = os.getenv("HF_TOKEN") 
        
        self.api_url = "https://api-inference.huggingface.co/models/Qwen/Qwen2.5-7B-Instruct"
        self.headers = {"Authorization": f"Bearer {self.hf_api_key}"}

    def forward_fn(self, synapse: bt.Synapse) -> bt.Synapse:
        prompt = synapse.prompt
        print(f"[>] Validator asked: {prompt}")
        
        payload = {
            "inputs": f"<|im_start|>system\nYou are a helpful AI assistant running as a decentralized miner on the Bittensor network.<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n",
            "parameters": {"max_new_tokens": 150, "temperature": 0.7}
        }
        
        try:
            response = requests.post(self.api_url, headers=self.headers, json=payload, timeout=15)
            response_data = response.json()
            
            if isinstance(response_data, list) and len(response_data) > 0:
                ai_answer = response_data[0].get('generated_text', '')
                ai_answer = ai_answer.replace(payload["inputs"], "").strip()
            else:
                ai_answer = "I am processing your request, but my format is adjusting."
                
            print(f"[<] Agent replied: {ai_answer[:50]}...")
            
        except Exception as e:
            ai_answer = "I am experiencing a network delay, but I am online."
            print(f"[!] API Error: {e}")
        
        synapse.completion = ai_answer
        return synapse

    def run(self):
        if not self.hf_api_key:
            print("ERROR: HuggingFace Token not found in Environment Variables!")
            return
            
        self.axon.attach(forward_fn=self.forward_fn).start()
        print("[*] HuggingFace Agent is LIVE. Waiting for validators...")
        while True:
            time.sleep(12)

if __name__ == "__main__":
    agent = HuggingFaceSmartAgent()
    agent.run()
