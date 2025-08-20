from pydantic import BaseModel
from agents import Agent,Runner,RunContextWrapper,set_tracing_disabled,GuardrailFunctionOutput,InputGuardrailTripwireTriggered,input_guardrail,OpenAIChatCompletionsModel
import os 
from openai import AsyncOpenAI
from dotenv import load_dotenv
import asyncio
load_dotenv()
api_key=os.getenv("GEMINI_API_KEY")
print("API Key loaded:", api_key is not None)

external_client=AsyncOpenAI(
    api_key=api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai"
)

model_provider=OpenAIChatCompletionsModel(
    model="gemini-1.5-flash",
    openai_client=external_client
)

set_tracing_disabled(disabled=True)


class MathHomeWorkOutput(BaseModel):
    is_math_homework:bool
    reasoning:str

guadrail_agent=Agent(
    name="Guadrail check",
    instructions="check if the user is asking you to do their math homework",
    model=model_provider,
    output_type=MathHomeWorkOutput
)

@input_guardrail
async def math_guadrial(ctx:RunContextWrapper[None],agent:Agent,input:str|list)->GuardrailFunctionOutput:
    result=await Runner.run(
        guadrail_agent,
        input,
        context=ctx.context
    )
    print("Guardrail LLM result:", result.final_output)  # 👈 Debug output
    return GuardrailFunctionOutput(
        output_info=result.final_output,
        tripwire_triggered=result.final_output.is_math_homework,

    )

agent=Agent(
    name="Customer Support Agent",
    instructions="You are a customer support agent. You help customer with their question.",
    input_guardrails=[math_guadrial],
    model=model_provider,
    
    
)

async def main():
    try:
      await Runner.run(
        agent,
        "write a poem about a moon", )
      print("Math home work guadrial not tripped")
    except InputGuardrailTripwireTriggered:
       print("Math home work guadrial tripped")


asyncio.run(main())