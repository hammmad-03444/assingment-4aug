
import os
from pydantic import BaseModel
from agents import Agent,Runner,OpenAIChatCompletionsModel,set_tracing_disabled,RunContextWrapper,InputGuardrailTripwireTriggered,OutputGuardrailTripwireTriggered,input_guardrail,output_guardrail,GuardrailFunctionOutput,function_tool
from openai import AsyncOpenAI
from dotenv import load_dotenv
load_dotenv()

api_key=os.getenv("GEMINI_API_KEY")

external_client=AsyncOpenAI(
    api_key=api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai"  
)

model=OpenAIChatCompletionsModel(
    model="gemini-1.5-flash",
    openai_client=external_client
)

set_tracing_disabled(disabled=True)

class Account(BaseModel):
    name:str
    pin:int
class My_Output(BaseModel):
    response:str

class BankOutput(BaseModel):
    is_not_bank_related:bool
    reasoning:str

class OutputCheck(BaseModel):
    is_not_bank_related:bool
    reasoning:str

set_tracing_disabled(disabled=True)
guadrial_agent=Agent(
    name="Guadrail Agent",
    instructions="You are a guadrial agent you check the user if asking you bank related question ",
    model=model,
    output_type=BankOutput
)
@input_guardrail
async def is_user(ctx:RunContextWrapper[None], agent:Agent, input:str)->GuardrailFunctionOutput:
    result=await Runner.run(guadrial_agent, input,context=ctx.context)
    print("Guardrail LLM result:", result.final_output)  # 👈 Debug output
    return GuardrailFunctionOutput(
        output_info=result.final_output,
        tripwire_triggered=result.final_output.is_not_bank_related
    )

output_guadrail_agent=Agent(
    name="Output Guadrail",
    instructions="You are a output guadrial agent Inspect the agent's final output and return whether it contains bank-related, safe content only. Return 'is_bank_queries' boolean and reasoning",
    model=model,
    output_type=OutputCheck

)

@output_guardrail
async def is_bank_queries(ctx:RunContextWrapper[My_Output], agent:Agent, final_output:My_Output)->GuardrailFunctionOutput:
    result=await Runner.run(output_guadrail_agent, input=final_output.response, context=ctx.context)
    print("Guardrail LLM result:", result.final_output)  # 👈 Debug output
    return GuardrailFunctionOutput(
        output_info=result.final_output,
        tripwire_triggered=result.final_output.is_not_bank_related
    )

def check_user(ctx:RunContextWrapper[Account],agent:Agent)->bool:
    print("Context:", ctx.context)  # Debug print
    print("Name:", ctx.context.name, "Pin:", ctx.context.pin)
    if ctx.context.name=="John" and ctx.context.pin==1234:
        return True
    return False
    

@function_tool(is_enabled=check_user)
def get_balance(account_no:str)->My_Output:
    return f"The Balance of account is $10000"

# --- Handoff agents (minimum 2 as requested) ---
loan_agent = Agent(
    name="Loan Agent",
    instructions="You are a Loan agent. Provide basic information about loans, eligibility, types, interest, terms, and next steps.",
)

customer_agent = Agent(
    name="Customer Agent",
    instructions="You are the Customer Support agent. Help customers with deposit/withdrawal/refund/authentication questions and politely ask for missing info.",
)


bank_agent=Agent(
    name="Bank Agent",
    instructions="You are a bank agent. Handle balance inquiries, deposits, withdrawals, transfers, refunds. Authenticate user before revealing sensitive details . If unsure, hand off to customer_agent or loan_agent.",
    model=model,
    handoffs=[loan_agent,customer_agent],
    input_guardrails=[is_user],
    output_guardrails=[is_bank_queries],
    tools=[get_balance],
    output_type=My_Output
    
    
    
)
user_context=Account(name="John",pin=1234)
try:
    result=Runner.run_sync(bank_agent,input="I want to check my account balance my account number is 99999",context=user_context)
    print(result.final_output)
    # print("Agent result:", result.final_output.response)
except InputGuardrailTripwireTriggered:
    print("Input guardrail tripped: user input deemed not bank-related.")
except OutputGuardrailTripwireTriggered:
    print("Output guardrail tripped: agent produced non-bank or unsafe output.")

    # Example 2: not-bank-related request (should trip input guardrail)
try:
    Runner.run_sync(bank_agent, "Help me solve my math homework: 2x + 3 = 11", context=user_context)
    print("Unexpected: guardrail didn't trip for non-bank input.")
except InputGuardrailTripwireTriggered:
    print("Correctly trapped: non-bank input detected by input guardrail.")
except OutputGuardrailTripwireTriggered:
    print("Output guardrail tripped (unexpected for this test).")
