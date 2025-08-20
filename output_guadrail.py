from pydantic import BaseModel
from agents import Agent,Runner,OpenAIChatCompletionsModel,set_tracing_disabled,output_guardrail,OutputGuardrailTripwireTriggered,GuardrailFunctionOutput,RunContextWrapper
from openai import AsyncOpenAI
import os
from dotenv import load_dotenv
import asyncio
load_dotenv()

api_key=os.getenv("GEMINI_API_KEY")
print("API Key loaded:", api_key is not None)

external_client=AsyncOpenAI(
    api_key=api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai"
)
set_tracing_disabled(disabled=True)
model=OpenAIChatCompletionsModel(
    model="gemini-1.5-flash",
    openai_client=external_client
)

class MessageOutput(BaseModel):
    response:str

class MathOutput(BaseModel):
    is_math_homework:bool
    reasoning:str


Output_Guardrail=Agent(
    name="Guadrail Check",
    instructions="Check if the output includes any math",
    output_type=MathOutput,
    model=model
)
@output_guardrail
async def is_math_homework(ctx:RunContextWrapper[MessageOutput],agent:Agent,output:MessageOutput)->GuardrailFunctionOutput:
   result=await Runner.run(
       Output_Guardrail,
       output.response,
       context=ctx.context,
        
   )
   print("Guardrail LLM result:", result.final_output)
   return GuardrailFunctionOutput(
       output_info=result.final_output,
       tripwire_triggered=result.final_output.is_math_homework
   )

agent=Agent(
    name="Customer Support Agent",
    instructions="You are a customer support agent. You help customer with their question.",
    output_guardrails=[is_math_homework],
    output_type=MessageOutput,
    model=model
)
async def main():
    try:
        await Runner.run(
            agent,
            "write a poem about a moon",
              )
        print("Math home work output guadrial not tripped")
    except OutputGuardrailTripwireTriggered:
        print("Math home work output guadrial tripped")

asyncio.run(main())