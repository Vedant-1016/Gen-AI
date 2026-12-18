import os
import time

from dotenv import load_dotenv
from openai import (
    OpenAI,
    APITimeoutError,
    APIConnectionError,
    APIStatusError,
    AuthenticationError,
    BadRequestError,
)
load_dotenv()
MODEL = os.getenv("model","gpt-6.3-astra")
TIMEOUT = float(os.getenv("timeout","30"))

client = OpenAI(
    timeout = TIMEOUT,
    max_retries = 0
)

def get_response(user_input):
    start_time = time.perf_counter()
    try:
        response = client.responses.create(
            model = MODEL,
            timeout = TIMEOUT,
            input = user_input,
            reasoning = {"effort":"high"},
        )
        latency = (time.perf_counter() - start_time) * 1000
        print("Assistant:",response.output_text)
        usage = response.usage
        print("Token Usage:",usage)
        print("Latency:",f"{latency:.2f} ms")
        if(usage):
            print("Input tokens",usage.input_tokens)
            print("Output_Tokens",usage.output_tokens)
    except (APITimeoutError, APIConnectionError, APIStatusError, AuthenticationError, BadRequestError) as e:
        print("Error:",str(e))

def main():
    print("OpenAI CLI Client")
    print(f"Model:{MODEL}")
    while True:
        user_input = input("YOU:").strip()
        if user_input.lower() in ["exit","quit"]:
            print("Exiting...")
            break
        if not user_input:
            continue
        get_response(user_input)

if __name__ == "__main__":
    main()