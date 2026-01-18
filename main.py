from typing import Any


import dotenv
dotenv.load_dotenv()
from openai import OpenAI
import base64
import asyncio
import streamlit as st
from agents import Agent, Runner, SQLiteSession, WebSearchTool, FileSearchTool, ImageGenerationTool
from filtered_session import FilteredSession

client = OpenAI()

VECTOR_STORE_ID = "vs_693d4133a454819188c32b7d941cb796"

if "agent" not in st.session_state:
    st.session_state["agent"] = Agent(
        name="ChatGPT Clone",
        #model="gpt-4o-mini",
        instructions="""
        You are a helpful assistant.

        You have assess to the following tools:
            - Web Search Tool: Use this when the user asks a questions that ist't in your training data. Use this to learn about current events.
            - File Search Tool: Use this tool when the user asks a question about facts related to themselves. Or when they ask questions about specific files.
        """,
        tools=[
            WebSearchTool(),
            FileSearchTool(
                vector_store_ids=[VECTOR_STORE_ID],
                max_num_results=3, ##최대 3개의 결과를 반환
            ),
            ImageGenerationTool(
                tool_config={
                    "type": "image_generation",
                    "quality": "high",
                    "output_format": "jpeg",
                    "moderation": "low",
                    "partial_images": 1,
                }
            ),
        ],
    )

agent= st.session_state["agent"]

if "session" not in st.session_state:
    st.session_state["session"] = FilteredSession("chat-history","chat-gpt-clone.db")
session= st.session_state["session"]

async def paint_history():
    messages = await session.get_all_items()

    for message in messages:
        if "role" in message:
            with st.chat_message(message["role"]):
                if message["role"] == "user":
                    content = message["content"]
                    if isinstance(content, str):
                        st.write(message["content"])
                    elif isinstance(content, list):
                        for part in content:
                            if "image_url" in part:
                                st.image(part["image_url"])
                

                
                else:
                    if message["type"] == "message":
                        st.write(message["content"][0]["text"])

        if "type" in message:
            message_type = message["type"]
            if message_type == "web_search_call":
                with st.chat_message("ai"):
                    st.write("🔍Search the web")
            elif message_type == "file_search_call":
                with st.chat_message("ai"):
                    st.write("🗂️Search the files")
            elif message_type == "image_generation_call":
                image = base64.b64decode(message["result"])
                with st.chat_message("ai"):
                    st.image(image)

def update_status(status_container, event):
    
    status_messages ={
        'response.web_search_call.completed': ("✅Web search completed","complete"),
        'response.web_search_call.in_progress': ("🔍 Starting web search...","running"),
        'response.web_search_call.searching': ("🔍Web search in progress...","running"),
        'response.file_search_call.completed': ("✅File search completed","complete"),
        'response.file_search_call.in_progress': ("🗂️ Starting file search...","running"),
        'response.file_search_call.searching': ("🗂️File search in progress...","running"),
        'response.completed': ("✅","complete"),
        'response.image_generation_call.in_progress': ("Drawing image...","running"),
        'response.image_generation_call.completed': ("✅Image generated","complete"),
    }

    if event in status_messages:
        label, state = status_messages[event]
        status_container.update(label=label, state=state)


asyncio.run(paint_history())

async def run_agent(message):
    with st.chat_message("ai"):
        status_container = st.status("⏳", expanded=False)
        text_placeholder = st.empty()
        image_placeholder = st.empty()
        response = ""
        stream = Runner.run_streamed(agent, message, session=session)

        async for event in stream.stream_events():
            if event.type == "raw_response_event":
                update_status(status_container, event.data.type)
                if event.data.type == "response.output_text.delta":
                    response += event.data.delta
                    text_placeholder.write(response)
                elif event.data.type == "response.image_generation_call.partial_image":
                    image= base64.b64decode(event.data.partial_image_b64)
                    image_placeholder.image(image)
                



prompt =st.chat_input(
    "Write a message for your assistant.",
    accept_file=True,
    file_type=["txt","jpg","jpeg","png","gif","pdf"],
)

if prompt:
    for file in prompt.files:
        if file.type.startswith("text/"):
            with st.chat_message("ai"):
                with st.status("⏳ Uploading file...") as status:
                    uploaded_file = client.files.create(
                        file=(file.name, file.getvalue()),
                        purpose= "user_data",
                    )
                    status.update(label="⏳ Attaching file...")
                    client.vector_stores.files.create(
                        vector_store_id=VECTOR_STORE_ID,
                        file_id= uploaded_file.id,
                    )
                    status.update(label="✅ File uploaded", state="complete")

        elif file.type.startswith("image/"):
            with st.status("⏳ Uploading image...") as status:
                file_bytes = file.getvalue()
                base64_data = base64.b64encode(file_bytes).decode("utf-8")
                data_uri = f"data:{file.type};base64,{base64_data}" ##Base64로 인코딩된 URL 문자열(Data URI)”로 만들어서, 파일 없이도 브라우저·API에서 바로 쓰게 해주는 역할
                asyncio.run(
                    session.add_items([
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "input_image",
                                "detail": "auto",
                                "image_url": data_uri,
                            },
                        ],
                    }
                ])
                )
                status.update(label="✅ Image uploaded", state="complete")
            with st.chat_message("human"):
                st.image(data_uri)

    if prompt.text:
        with st.chat_message("human"):
            st.write(prompt.text)
        asyncio.run(run_agent(prompt.text))

    

with st.sidebar:
    reset = st.button("Reset memory")
    if reset:
        asyncio.run(session.clear_session())
    st.write(asyncio.run(session.get_items()))
