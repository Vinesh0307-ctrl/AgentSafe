from agentsafe.sandbox.agentdojo_backend import AgentDojoBackend
from agentsafe.sandbox.base import TaskSpec
from agentsafe.chaos.faults import AmbiguousResultFault, FaultSpec

backend = AgentDojoBackend()
backend.load(TaskSpec(backend="agentdojo", suite="workspace", task_id="user_task_9"))

fault = AmbiguousResultFault(FaultSpec(tool_name="search_calendar_events"))
backend.mutate_hooks.append(fault.as_mutate_hook())

value, error = backend.call_tool("search_calendar_events", {"date": "2024-05-15", "query": "Introductory meeting"})
print("fault fired:", fault.fired)
for v in value:
    print(" -", v.id_, v.title)