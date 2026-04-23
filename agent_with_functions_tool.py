import os
import json
from dotenv import load_dotenv

# Add references
from azure.ai.projects import AIProjectClient
from azure.ai.projects.models import FunctionTool
from azure.identity import DefaultAzureCredential
from azure.ai.projects.models import PromptAgentDefinition, FunctionTool
from functions import next_visible_event, calculate_observation_cost, generate_observation_report


def main():
    # Clear the console
    os.system('cls' if os.name == 'nt' else 'clear')

    # Load environment variables from .env file
    load_dotenv()
    project_endpoint = "https://ai-103-demo-res.services.ai.azure.com/api/projects/ai-103-demo-proj"
    model_deployment = "gpt-5.4-model"

    # Connect to the project client
    credential = DefaultAzureCredential()
    project_client = AIProjectClient(
        endpoint=project_endpoint, credential=credential)
    openai_client = project_client.get_openai_client()

    # Define the event function tool
    event_tool = FunctionTool(
        name="next_visible_event",
        description="Get the next visible event in a given location.",
        parameters={
            "type": "object",
            "properties": {
                "location": {
                    "type": "string",
                    "description": "continent to find the next visible event in (e.g. 'north_america', 'south_america', 'australia')",
                },
            },
            "required": ["location"],
            "additionalProperties": False,
        },
        strict=True,
    )

    # Define the observation cost function tool
    cost_tool = FunctionTool(
        name="calculate_observation_cost",
        description="Calculate the cost of an observation based on the telescope tier, number of hours, and priority level.",
        parameters={
            "type": "object",
            "properties": {
                "telescope_tier": {
                    "type": "string",
                    "description": "the tier of the telescope (e.g. 'standard', 'advanced', 'premium')",
                },
                "hours": {
                    "type": "number",
                    "description": "the number of hours for the observation",
                },
                "priority": {
                    "type": "string",
                    "description": "the priority level of the observation (e.g. 'low', 'normal', 'high')",
                },
            },
            "required": ["telescope_tier", "hours", "priority"],
            "additionalProperties": False,
        },
        strict=True,
    )

    # Define the observation report generation function tool
    report_tool = FunctionTool(
        name="generate_observation_report",
        description="Generate a report summarizing an astronomical observation",
        parameters={
            "type": "object",
            "properties": {
                "event_name": {
                    "type": "string",
                    "description": "the name of the astronomical event being observed",
                },
                "location": {
                    "type": "string",
                    "description": "the location of the observer",
                },
                "telescope_tier": {
                    "type": "string",
                    "description": "the tier of the telescope used for the observation (e.g. 'standard', 'advanced', 'premium')",
                },
                "hours": {
                    "type": "number",
                    "description": "the number of hours the telescope was used for the observation",
                },
                "priority": {
                    "type": "string",
                    "description": "the priority level of the observation (e.g. 'low', 'normal', 'high')",
                },
                "observer_name": {
                    "type": "string",
                    "description": "the name of the person who conducted the observation",
                },
            },
            "required": ["event_name", "location", "telescope_tier", "hours", "priority", "observer_name"],
            "additionalProperties": False,
        },
        strict=True,
    )

    # Create a new agent with the function tools
    agent = project_client.agents.create_version(
        agent_name="astronomy-agent",
        definition=PromptAgentDefinition(
            model=model_deployment,
            instructions="""You are an astronomy observations assistant that helps users find 
                information about astronomical events and calculate telescope rental costs. 
                Use the available tools to assist users with their inquiries.""",
            tools=[event_tool, cost_tool, report_tool],
        ),
    )

    # Create a thread for the chat session
    conversation = openai_client.conversations.create()

    while True:
        user_input = input(
            "Enter a prompt for the astronomy agent. Use 'quit' to exit.\nUSER: ").strip()
        if user_input.lower() == "quit":
            print("Exiting chat.")
            break

        # Send the user message as input, then empty string on subsequent function-call loops
        next_input = user_input
        while True:
            # Retrieve the agent's response, which may include function calls
            response = openai_client.responses.create(
                conversation=conversation.id,
                input=next_input,
                extra_body={"agent_reference": {
                    "name": agent.name, "type": "agent_reference"}},
            )
            # Check the run status for failures
            if response.status == "failed":
                print(f"Response failed: {response.error}")
                break

            # Check if any output item is a final message (may not be at index 0)
            if response.output_text:
                print(f"AGENT: {response.output_text}")
                break

            # Process function calls and accumulate results for the next call
            function_call_results = []
            for item in response.output:
                if item.type == "function_call":
                    result = None
                    if item.name == "next_visible_event":
                        result = next_visible_event(
                            **json.loads(item.arguments))
                    elif item.name == "calculate_observation_cost":
                        result = calculate_observation_cost(
                            **json.loads(item.arguments))
                    elif item.name == "generate_observation_report":
                        result = generate_observation_report(
                            **json.loads(item.arguments))

                    # Accumulate function call output for the next iteration
                    function_call_results.append({
                        "type": "function_call_output",
                        "call_id": item.call_id,
                        "output": result,
                    })

            if not function_call_results:
                print("No actionable output items. Exiting loop.")
                break

            # Pass all accumulated function results as input to the next call
            next_input = function_call_results

    # Delete the agent when done
    project_client.agents.delete_version(
        agent_name=agent.name, agent_version=agent.version)
    print("Deleted agent.")
    openai_client.close()
    project_client.close()
    credential.close()


if __name__ == '__main__':
    main()
