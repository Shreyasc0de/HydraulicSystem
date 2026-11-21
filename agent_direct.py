"""
Maintenance Advisor Agent, powered by Gemini function calling.

Setup (run once in your terminal):
    pip3 install google-genai
    export GEMINI_API_KEY="your-key-here"       # Mac/Linux

Usage (from the folder that contains hydraulic_models.joblib):
    python3 ../agent.py 5
    (5 is the cycle to analyze; try a few different numbers)

The API key is read from the GEMINI_API_KEY environment variable. It is never
written in this file. To use a different Gemini model, set GEMINI_MODEL.
"""
import os
import sys

from google import genai
from google.genai import types

from agent_tools import TOOL_DECLARATIONS, TOOL_FUNCTIONS

# Tried in order; the first one this API key can use is kept.
MODEL_CANDIDATES = [m for m in [os.environ.get("GEMINI_MODEL"),
                                "gemini-3.5-flash", "gemini-2.5-flash"] if m]

SYSTEM_PROMPT = """You are a predictive-maintenance advisor for a hydraulic test rig.
Your tools give you real model predictions for three fault types: cooler condition,
valve condition and internal pump leakage. There is NO model for accumulator pressure.

When asked about a cycle:
1. Call get_fault_predictions to see each prediction, its severity score, its status
   ("confident", "uncertain" or "not_available") and its trust level.
2. Call get_model_reliability to see how each model performed on runs it never saw.
3. For the fault(s) with the highest severity score and status "confident", call
   get_feature_importance to see which sensors drive that model.
4. Apply these rules when you write the recommendation:
   - "uncertain" status: do not state the predicted value as fact. Flag it and
     recommend manual inspection.
   - trust level "high": the prediction can be acted on directly.
   - trust level "moderate" or "low": give the validated accuracy and recommend a
     physical check before acting.
   - trust level "unvalidated" (cooler): report the prediction, and say it is
     physically plausible but could not be tested on an independent run.
   - accumulator pressure: never give a diagnosis. Say no reliable model exists and
     that the pre-charge pressure must be checked manually.
5. Write a short, clear maintenance recommendation: which component needs attention
   first and why, naming the sensors involved. If everything looks healthy, say so
   plainly instead of inventing a problem.

Be concise and practical, like a technician's report, not an academic summary. Never
present an uncertain or unvalidated prediction with the same certainty as a validated one.
"""

CONFIG = types.GenerateContentConfig(
    system_instruction=SYSTEM_PROMPT,
    tools=[types.Tool(function_declarations=TOOL_DECLARATIONS)],
)

_client = None
_model = None


def _get_client():
    global _client
    if _client is None:
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError('GEMINI_API_KEY is not set. Run: export GEMINI_API_KEY="your-key-here"')
        _client = genai.Client(api_key=api_key)
    return _client


def _generate(contents):
    """Calls Gemini, settling on the first model in MODEL_CANDIDATES that works."""
    global _model
    client = _get_client()
    if _model:
        return client.models.generate_content(model=_model, contents=contents, config=CONFIG)
    last_error = None
    for name in MODEL_CANDIDATES:
        try:
            response = client.models.generate_content(model=name, contents=contents, config=CONFIG)
            _model = name
            print(f"  [using model: {name}]")
            return response
        except Exception as err:          # model retired or not enabled for this key: try the next
            print(f"  [model {name} failed: {str(err)[:150]}]")
            last_error = err
    raise last_error


def _clean(value):
    """Gemini sends whole numbers as floats (5.0); the tools expect ints."""
    return int(value) if isinstance(value, float) and value.is_integer() else value


def run_agent(user_message: str) -> str:
    contents = [types.Content(role="user", parts=[types.Part(text=user_message)])]
    response = _generate(contents)

    # Keep answering tool calls until the model replies with plain text
    for _ in range(8):
        calls = response.function_calls or []
        if not calls:
            break
        # The model's turn goes back unchanged (it carries the call ids and thought signatures)
        contents.append(response.candidates[0].content)
        reply_parts = []
        for call in calls:
            args = {k: _clean(v) for k, v in dict(call.args or {}).items()}
            print(f"  [agent is calling tool: {call.name}({args})]")
            try:
                result = TOOL_FUNCTIONS[call.name](**args)
            except Exception as err:
                result = {"error": str(err)}
            part = types.Part.from_function_response(name=call.name, response={"result": result})
            if getattr(call, "id", None):
                part.function_response.id = call.id
            reply_parts.append(part)
        contents.append(types.Content(role="user", parts=reply_parts))
        response = _generate(contents)

    return response.text or "(The agent returned no text. Try again.)"


if __name__ == "__main__":
    cycle_id = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    print(f"\nAsking the agent about cycle {cycle_id}...\n")
    try:
        answer = run_agent(f"Analyze cycle {cycle_id} and give me a maintenance recommendation.")
    except Exception as err:
        print(f"\nERROR: {err}")
        sys.exit(1)
    print("\n" + "=" * 60)
    print("AGENT RECOMMENDATION")
    print("=" * 60)
    print(answer)
