# Learning Agentic Flows from the Libra Codebase

This guide helps you understand how to build agentic AI workflows by studying this codebase.

## Overview: The Agentic Flow

```
User Input → LangGraph Agent → Tools → State Updates → SSE Stream → UI
```

**Key files to study in order:**

| Order | File | Purpose |
|-------|------|---------|
| 1 | `backend/app/agent/state.py` | Defines the agent's state schema |
| 2 | `backend/app/agent/graph.py` | The LangGraph workflow definition |
| 3 | `backend/app/agent/prompts.py` | System prompts that guide agent behavior |
| 4 | `backend/app/agent/tools/` | Tools the agent can invoke |
| 5 | `backend/app/api/chat.py` | SSE streaming to frontend |

---

## Step 1: Understand Agent State

**File:** `backend/app/agent/state.py`

Agent state is the backbone of any agentic system. It defines:
- What data flows through the graph
- How messages accumulate (using `add_messages` reducer)

```python
from typing import Annotated, TypedDict
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

class PlanningState(TypedDict):
    # Conversation history - add_messages is a REDUCER that appends new messages
    messages: Annotated[list[BaseMessage], add_messages]

    # Context identifier
    session_id: str

    # Generated output
    tasks: list[dict[str, str | None]]

    # Completion flag
    is_complete: bool

    # Routing decision flag
    ready_to_create_tasks: bool
```

**Key Concept:** The `add_messages` annotation is a **reducer** - it tells LangGraph how to merge new messages with existing ones instead of replacing them.

### Execution State (More Complex)

```python
class ExecutionState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    session_id: str
    current_task_id: str | None      # Which task is being executed
    tasks: list[dict[str, str | None]]
    artifacts: list[dict[str, str | None]]  # Generated outputs
    task_result: str | None          # Summary from execution
    created_artifact: dict[str, str] | None
    is_complete: bool
    execution_start_time: str | None  # For date context in prompts
```

---

## Step 2: Build the Graph (Workflow)

**File:** `backend/app/agent/graph.py`

A LangGraph workflow has three components:

| Component | Purpose |
|-----------|---------|
| **Nodes** | Functions that transform state |
| **Edges** | Connections between nodes |
| **Conditional Edges** | Dynamic routing based on state |

### Building a Planning Graph

```python
from langgraph.graph import END, StateGraph

def create_planning_graph() -> StateGraph[PlanningState]:
    # 1. Create the graph with your state type
    builder: StateGraph[PlanningState] = StateGraph(PlanningState)

    # 2. Add nodes (each is an async function that returns state updates)
    builder.add_node("should_extract", should_extract_node)
    builder.add_node("chat_with_tasks", chat_with_tasks_node)
    builder.add_node("chat_only", chat_only_node)

    # 3. Set entry point
    builder.set_entry_point("should_extract")

    # 4. Add conditional routing based on state
    builder.add_conditional_edges(
        "should_extract",
        route_after_extraction,  # Function that returns next node name
        {
            "chat_with_tasks": "chat_with_tasks",
            "chat_only": "chat_only"
        }
    )

    # 5. Add terminal edges
    builder.add_edge("chat_with_tasks", END)
    builder.add_edge("chat_only", END)

    return builder
```

### Visual Flow

```
                    ┌─────────────────┐
                    │ should_extract  │
                    └────────┬────────┘
                             │
              ┌──────────────┴──────────────┐
              │ ready_to_create_tasks?      │
              ▼                             ▼
    ┌─────────────────┐          ┌─────────────────┐
    │ chat_with_tasks │          │   chat_only     │
    └────────┬────────┘          └────────┬────────┘
             │                            │
             └──────────┬─────────────────┘
                        ▼
                       END
```

### Node Functions

Each node is an async function that:
- Receives the current state
- Returns a dict of state updates (partial update, not full replacement)

```python
async def should_extract_node(state: PlanningState) -> dict[str, object]:
    """Evaluate conversation and extract tasks if ready."""
    messages = list(state["messages"])

    # Use structured output LLM to extract tasks
    result = await task_llm.ainvoke(messages_with_system)

    tasks = []
    if result.ready_to_create_tasks and result.tasks:
        tasks = [{"title": t.title, "description": t.description} for t in result.tasks]

    # Return state updates (only the fields you want to change)
    return {
        "tasks": tasks,
        "ready_to_create_tasks": result.ready_to_create_tasks,
    }
```

### Routing Functions

```python
def route_after_extraction(state: PlanningState) -> Literal["chat_with_tasks", "chat_only"]:
    """Route based on whether tasks were generated."""
    if state.get("ready_to_create_tasks", False) and state.get("tasks"):
        return "chat_with_tasks"
    return "chat_only"
```

---

## Step 3: Create Tools

**Files:** `backend/app/agent/tools/`

Tools give your agent capabilities. Use the `@tool` decorator from LangChain:

```python
from langchain_core.tools import tool

@tool
def web_search(query: str) -> str:
    """Search the web for current information.

    Use this tool when you need to find up-to-date information from the internet,
    such as recent news, current facts, or information that may have changed
    since your training data.

    Args:
        query: The search query to look up on the web

    Returns:
        A formatted string containing search results with titles, snippets, and URLs
    """
    try:
        client = TavilyClient(api_key=settings.tavily_api_key)
        response = client.search(query=query, max_results=5, search_depth="basic")

        results = response.get("results", [])
        if not results:
            return "No search results found for the query."

        formatted_results = []
        for i, result in enumerate(results, 1):
            title = result.get("title", "No title")
            content = result.get("content", "")
            url = result.get("url", "")
            formatted_results.append(f"{i}. {title}\n   {content}\n   URL: {url}")

        return "\n\n".join(formatted_results)

    except Exception as e:
        return f"Error performing web search: {e}"
```

**Key Point:** The docstring becomes the tool's description for the LLM - write it carefully!

### Available Tools in This Codebase

| Tool | Purpose |
|------|---------|
| `web_search` | Internet search via Tavily |
| `web_fetch` | Fetch and extract URL content |
| `calculator` | Mathematical calculations |
| `get_current_datetime` | Get current date/time |
| `format_date` | Format dates in different styles |
| `calculate_date_difference` | Calculate time between dates |
| `add_time_to_date` | Add/subtract time from dates |
| `get_day_of_week` | Get day of week for any date |
| `create_artifact` | Save outputs to database |
| `read_artifact` | Read saved outputs |
| `list_artifacts` | List all saved outputs |

### Dynamic Tool Loading

```python
def get_available_tools() -> list[Any]:
    """Get tools available based on configuration."""
    # Base tools always available
    tools: list[Any] = [
        calculator,
        get_current_datetime,
        format_date,
        create_artifact,
        read_artifact,
        list_artifacts,
    ]

    # Add optional tools based on config
    if settings.tavily_api_key:
        tools.insert(0, web_search)
        tools.insert(1, web_fetch)

    return tools
```

---

## Step 4: Build an Execution Loop with Tools

**File:** `backend/app/agent/execution_graph.py`

The execution graph shows a **ReAct pattern** (Reason + Act):

```python
from langgraph.prebuilt import ToolNode

def create_execution_graph() -> StateGraph[ExecutionState]:
    # Get available tools
    tools = get_available_tools()

    # 1. Create LLM with tools bound
    llm = ChatOpenAI(model="gpt-4o", streaming=True)
    llm_with_tools = llm.bind_tools(tools)

    # 2. Create a ToolNode (LangGraph helper that executes tools)
    tool_node = ToolNode(tools)

    # 3. Define the agent node
    async def agent_node(state: ExecutionState) -> dict[str, Any]:
        messages = list(state["messages"])

        # Build system message with task context
        system_msg = SystemMessage(content=EXECUTION_PROMPT.format(
            task_title=current_task["title"],
            task_description=current_task["description"],
            # ... other context
        ))

        # Prepend system message
        messages = [system_msg, *messages]

        # Get response from LLM (may include tool_calls)
        response = await llm_with_tools.ainvoke(messages)
        return {"messages": [response]}

    # 4. Define routing logic
    def should_continue(state: ExecutionState) -> Literal["tools", "artifact_creator"]:
        last_message = state["messages"][-1]
        if isinstance(last_message, AIMessage) and last_message.tool_calls:
            return "tools"  # Agent wants to use tools
        return "artifact_creator"  # Agent is finished

    # 5. Build the graph
    builder: StateGraph[ExecutionState] = StateGraph(ExecutionState)

    builder.add_node("agent", agent_node)
    builder.add_node("tools", tool_node)
    builder.add_node("artifact_creator", artifact_creator_node)

    builder.set_entry_point("agent")

    builder.add_conditional_edges(
        "agent",
        should_continue,
        {"tools": "tools", "artifact_creator": "artifact_creator"}
    )

    # Tools always go back to agent (the loop!)
    builder.add_edge("tools", "agent")

    # Artifact creator ends the graph
    builder.add_edge("artifact_creator", END)

    return builder
```

### Visual Flow (ReAct Loop)

```
           ┌───────────────────────────────┐
           │                               │
           ▼                               │
    ┌─────────────┐                        │
    │    agent    │──── has tool_calls? ───┤
    └─────────────┘         yes            │
           │                               │
           │ no                     ┌──────┴──────┐
           ▼                        │    tools    │
  ┌──────────────────┐              └─────────────┘
  │ artifact_creator │
  └────────┬─────────┘
           │
           ▼
          END
```

---

## Step 5: Stream Events with SSE

**Files:** `backend/app/api/chat.py`, `backend/app/services/agent_service.py`

Real-time streaming uses `astream_events`:

```python
async def chat(session_id: UUID, message: str) -> AsyncIterator[dict[str, Any]]:
    # Compile graph with checkpointer
    graph = get_planning_graph_builder().compile(checkpointer=self._checkpointer)

    config: RunnableConfig = {
        "configurable": {"thread_id": self._get_thread_id(session_id)}
    }

    # Create input state
    input_state: PlanningState = {
        "messages": [HumanMessage(content=message)],
        "session_id": str(session_id),
        "tasks": [],
        "is_complete": False,
        "ready_to_create_tasks": False,
    }

    # Stream events from the graph
    async for event in graph.astream_events(input_state, config=config, version="v2"):
        event_type = event.get("event")
        node_name = event.get("metadata", {}).get("langgraph_node", "")

        if event_type == "on_chat_model_stream":
            # Token-by-token content streaming
            chunk = event.get("data", {}).get("chunk")
            if chunk and hasattr(chunk, "content") and chunk.content:
                yield {"type": "content", "content": chunk.content}

        elif event_type == "on_chain_start" and node_name == "should_extract":
            yield {"type": "tasks_extracting"}

        elif event_type == "on_chain_end" and node_name == "should_extract":
            output = event.get("data", {}).get("output", {})
            tasks = output.get("tasks", [])
            if tasks:
                yield {"type": "tasks_updated", "tasks": tasks}

        elif event_type == "on_tool_start":
            yield {"type": "tool_call", "tool": event.get("name")}

        elif event_type == "on_tool_end":
            yield {"type": "tool_result", "output": event.get("data", {}).get("output")}

    yield {"type": "done"}
```

### SSE API Endpoint

```python
from fastapi import APIRouter
from fastapi.responses import StreamingResponse

@router.post("/{session_id}/chat")
async def chat(session_id: UUID, request: ChatRequest) -> StreamingResponse:
    async def event_stream() -> AsyncIterator[str]:
        async for event in agent_service.chat(session_id, request.message):
            event_type = event.get("type")

            if event_type == "content":
                yield f"event: content\ndata: {json.dumps(event)}\n\n"
            elif event_type == "tasks_updated":
                yield f"event: tasks_updated\ndata: {json.dumps(event)}\n\n"
            elif event_type == "done":
                yield f"event: done\ndata: {json.dumps({'type': 'done'})}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
```

### SSE Event Format

```
event: content
data: {"type": "content", "content": "Here's what I found..."}

event: tool_call
data: {"type": "tool_call", "tool": "web_search", "input": {"query": "..."}}

event: tasks_updated
data: {"type": "tasks_updated", "tasks": [{"title": "...", "description": "..."}]}
```

---

## Step 6: Persist State with Checkpointer

**File:** `backend/app/services/agent_service.py`

LangGraph checkpointers save state to a database for resumability:

```python
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg_pool import AsyncNullConnectionPool

class AgentService:
    _pool: AsyncNullConnectionPool | None = None
    _checkpointer: AsyncPostgresSaver | None = None

    async def initialize(self) -> None:
        # Create connection pool
        pool = AsyncNullConnectionPool(
            conninfo=settings.database_url,
            open=False,
            kwargs={"autocommit": True, "row_factory": dict_row},
        )
        await pool.open(wait=True)
        self._pool = pool

        # Create checkpointer
        checkpointer = AsyncPostgresSaver(pool)
        await checkpointer.setup()  # Creates tables automatically
        self._checkpointer = checkpointer

    def _get_thread_id(self, session_id: UUID) -> str:
        """Map session to LangGraph thread."""
        return f"session_{session_id}"

    async def chat(self, session_id: UUID, message: str):
        # Compile graph with checkpointer
        graph = get_planning_graph_builder().compile(checkpointer=self._checkpointer)

        # Each session gets a unique thread_id
        config = {"configurable": {"thread_id": self._get_thread_id(session_id)}}

        # State is automatically loaded/saved via checkpointer
        async for event in graph.astream_events(input_state, config=config):
            yield event
```

### Retrieving State Later

```python
async def get_messages_from_state(self, session_id: UUID) -> list[dict[str, Any]]:
    """Resume and read state from checkpoint."""
    graph = get_planning_graph_builder().compile(checkpointer=self._checkpointer)
    config = {"configurable": {"thread_id": self._get_thread_id(session_id)}}

    # Get current state from checkpoint
    state = await graph.aget_state(config)

    if state and state.values:
        return state.values.get("messages", [])
    return []
```

### Updating State Manually

```python
async def add_message_to_state(self, session_id: UUID, message: AIMessage):
    """Manually update checkpoint state."""
    graph = get_planning_graph_builder().compile(checkpointer=self._checkpointer)
    config = {"configurable": {"thread_id": self._get_thread_id(session_id)}}

    # Update state with new message
    await graph.aupdate_state(config, {"messages": [message]})
```

---

## Step 7: Use Structured Output

**File:** `backend/app/agent/graph.py`

Force the LLM to output structured data using Pydantic models:

```python
from pydantic import BaseModel, Field

class TaskItem(BaseModel):
    """A single task item."""
    title: str = Field(description="Short, action-oriented task title")
    description: str | None = Field(default=None, description="Optional detailed description")

class TaskList(BaseModel):
    """Structured output for task extraction."""
    tasks: list[TaskItem] = Field(default_factory=list)
    ready_to_create_tasks: bool = Field(
        default=False,
        description="True if the user's goal is clear enough to create tasks"
    )

# Create LLM with structured output
task_llm = ChatOpenAI(
    model="gpt-4o",
    streaming=False,  # Structured output doesn't support streaming
).with_structured_output(TaskList)

# Returns TaskList object, not raw text
result = await task_llm.ainvoke(messages)
tasks = result.tasks  # Typed access!
ready = result.ready_to_create_tasks
```

### Structured Output for Decisions

```python
class ArtifactDecision(BaseModel):
    """Structured output for artifact creation decision."""
    should_create: bool = Field(
        description="Whether this task result warrants saving as an artifact"
    )
    name: str | None = Field(default=None, description="Descriptive name for the artifact")
    artifact_type: Literal["document", "note", "summary", "plan", "other"] | None = Field(
        default=None, description="Type of artifact to create"
    )
    content: str | None = Field(
        default=None, description="Well-formatted artifact content"
    )

artifact_llm = ChatOpenAI(model="gpt-4o").with_structured_output(ArtifactDecision)
decision = await artifact_llm.ainvoke(messages)

if decision.should_create and decision.content:
    # Create the artifact
    await artifact_service.create(...)
```

---

## Step 8: Handle Edge Cases

**File:** `backend/app/agent/execution_graph.py`

### Interrupted Tool Calls

When execution is paused mid-tool-call, the checkpoint contains an AIMessage with `tool_calls` that don't have corresponding `ToolMessage` responses:

```python
async def fix_interrupted_tool_calls(graph: Any, config: dict[str, Any]) -> bool:
    """Fix checkpoint with pending tool calls by adding interruption responses."""
    state = await graph.aget_state(config)
    messages = state.values.get("messages", [])

    # Find the last AIMessage with tool_calls
    last_ai_msg = None
    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and msg.tool_calls:
            last_ai_msg = msg
            break

    if not last_ai_msg:
        return False

    # Find tool_calls without responses
    pending_ids = {tc["id"] for tc in last_ai_msg.tool_calls}
    for msg in messages:
        if isinstance(msg, ToolMessage):
            pending_ids.discard(msg.tool_call_id)

    if not pending_ids:
        return False

    # Add interruption responses
    responses = [
        ToolMessage(
            content="[Tool call interrupted - please retry]",
            tool_call_id=tc["id"],
            name=tc.get("name", "unknown"),
        )
        for tc in last_ai_msg.tool_calls
        if tc["id"] in pending_ids
    ]

    await graph.aupdate_state(config, {"messages": responses})
    return True
```

---

## Quick Start: Build Your First Agent

```python
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain_core.messages import BaseMessage, HumanMessage
from typing import TypedDict, Annotated
from langgraph.graph.message import add_messages

# 1. Define state
class MyState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

# 2. Create node function
async def chat_node(state: MyState) -> dict:
    llm = ChatOpenAI(model="gpt-4o")
    response = await llm.ainvoke(state["messages"])
    return {"messages": [response]}

# 3. Build graph
builder = StateGraph(MyState)
builder.add_node("chat", chat_node)
builder.set_entry_point("chat")
builder.add_edge("chat", END)

# 4. Compile and run
graph = builder.compile()
result = await graph.ainvoke({
    "messages": [HumanMessage(content="Hello!")]
})

print(result["messages"][-1].content)
```

---

## Architecture Summary

```
┌─────────────────────────────────────────────────────────────────┐
│                         Frontend (React)                         │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────────┐   │
│  │  Chat UI     │  │  Tasks Panel │  │  Artifacts Panel     │   │
│  └──────┬───────┘  └──────┬───────┘  └──────────┬───────────┘   │
│         │                 │                      │               │
│         └─────────────────┴──────────────────────┘               │
│                           │ SSE                                  │
└───────────────────────────┼──────────────────────────────────────┘
                            │
┌───────────────────────────┼──────────────────────────────────────┐
│                      FastAPI Backend                             │
│  ┌────────────────────────┴─────────────────────────────────┐   │
│  │                    API Endpoints                          │   │
│  │  /sessions/{id}/chat    /sessions/{id}/execute           │   │
│  └────────────────────────┬─────────────────────────────────┘   │
│                           │                                      │
│  ┌────────────────────────┴─────────────────────────────────┐   │
│  │                   Agent Service                           │   │
│  └────────────────────────┬─────────────────────────────────┘   │
│                           │                                      │
│  ┌────────────────────────┴─────────────────────────────────┐   │
│  │                  LangGraph Agents                         │   │
│  │  ┌─────────────────┐    ┌─────────────────────────────┐  │   │
│  │  │ Planning Graph  │    │     Execution Graph         │  │   │
│  │  │                 │    │                             │  │   │
│  │  │ extract → chat  │    │ agent ⟷ tools → artifact   │  │   │
│  │  └─────────────────┘    └─────────────────────────────┘  │   │
│  └──────────────────────────────────────────────────────────┘   │
│                           │                                      │
│  ┌────────────────────────┴─────────────────────────────────┐   │
│  │              PostgreSQL Checkpointer                      │   │
│  │              (State Persistence)                          │   │
│  └──────────────────────────────────────────────────────────┘   │
└──────────────────────────────────────────────────────────────────┘
```

---

## Learning Resources

### LangGraph Documentation
- [LangGraph Concepts](https://langchain-ai.github.io/langgraph/concepts/)
- [How-to Guides](https://langchain-ai.github.io/langgraph/how-tos/)

### LangChain Documentation
- [Tools](https://python.langchain.com/docs/modules/tools/)
- [Structured Output](https://python.langchain.com/docs/modules/model_io/chat/structured_output/)

### This Codebase
- Study the files in the order listed at the top of this guide
- Run the application locally and observe the SSE events in browser DevTools
- Add logging to understand the flow of events through the graph
