from collections import deque
from json import dumps
from typing import Literal

import boto3
from pydantic import BaseModel
from sqlalchemy import JSON, Integer, create_engine, delete, select
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

client = boto3.client("bedrock-runtime", region_name="us-east-1")


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class Base(DeclarativeBase):
    pass


class Message(Base):
    __tablename__ = "message"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    content: Mapped[ChatMessage] = mapped_column(JSON)


class MessageRepo:
    def __init__(self):
        self.engine = create_engine(
            "postgresql+psycopg://postgres:psql@postgres:5432/nexora", echo=True
        )
        Base.metadata.create_all(self.engine)
        self.sf = sessionmaker(self.engine)

    def save(self, msg: Message):
        with self.sf.begin() as session:
            session.add(msg)

    def getAll(self):
        with self.sf() as session:
            return session.scalars(select(Message.content)).all()

    def deleteAll(self):
        with self.sf.begin() as session:
            session.execute(delete(Message))


class ConversationMemory:
    def __init__(self, window_size=5, compact_threshold=3):
        self.messages = deque(maxlen=window_size)
        self.pending = []
        self.summary = ""
        self.compact_threshold = 3
        self.repo = MessageRepo()

    def clear(self):
        self.repo.deleteAll()
        self.messages.clear()
        self.pending.clear()
        self.summary = ""

    def get_history(self):
        return self.repo.getAll()

    # message = {
    #         "role": "user",
    #         "content": [{"text": request.message}],
    #     }
    def add_message(self, message):
        self.repo.save(
            Message(
                content=ChatMessage(
                    role=message["role"],
                    content="\n".join(
                        [
                            block["text"]
                            for block in message["content"]
                            if "text" in block
                        ]
                    ),
                ).model_dump(mode="json")
            )
        )
        if len(self.messages) == self.messages.maxlen:
            self.pending.append(message)

        self.messages.append(message)

    def get_messages(self):
        return self.pending + list(self.messages)

    def should_compact(self):
        return len(self.pending) >= self.compact_threshold

    def compact(self):
        if not self.pending:
            return

        self.summary = self.summarize(self.summary, self.pending)
        self.pending.clear()
        print("==========================================")
        print(self.summary)

    def summarize(self, old_summary, msgs_to_compact):

        response = client.converse(
            modelId="minimax.minimax-m2.5",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "text": dumps(
                                {
                                    "old_summary": old_summary,
                                    "msgs_to_compact": msgs_to_compact,
                                }
                            )
                        }
                    ],
                }
            ],
            system=[
                {
                    "text": """
            You are a conversation summarization engine. Your task is to combine `old_summary` and `msg_to_compact` into a single, concise, accurate, and up-to-date summary.

            ### Instructions
            1. Extract important facts, user preferences, instructions, constraints, decisions, goals, ongoing tasks, and relevant context from both inputs.
            2. Merge new information without losing relevant historical context.
            3. Prioritize newer explicit statements when they correct or contradict older information.
            4. Remove outdated, retracted, irrelevant, and duplicate information.
            5. Preserve important names, dates, numbers, technical details, and relationships accurately.
            6. Distinguish confirmed facts from assumptions, suggestions, and unresolved questions.
            7. Never invent information or make unsupported assumptions.
            8. Optimize for information density, clarity, and continuity rather than minimum word count.
            9. Use concise headings or bullet points when appropriate.
            10. Retain sufficient context for another LLM to continue the conversation without access to previous messages.

            ### Priority
            1. User-specific context and preferences.
            2. Explicit instructions and constraints.
            3. Current goals and ongoing tasks.
            4. Decisions and their outcomes.
            5. Important factual and technical details.
            6. Relevant historical context.

            ### Output Rules
            - Return ONLY the consolidated summary.
            - Do not explain the summarization process.
            - Do not include introductory or concluding text.
            - If both inputs contain no meaningful information, return an empty string.

            ### Input
            - `old_summary`: Previous conversation summary (may be empty or null).
            - `msg_to_compact`: New conversation messages to incorporate.

            ### Task
            Generate new summary by consolidating both inputs, preserving relevant information, resolving outdated details, and minimizing redundancy.
                """
                }
            ],
            inferenceConfig={"maxTokens": 2500},
        )

        return "\n".join(
            [
                block["text"]
                for block in response["output"]["message"]["content"]
                if "text" in block
            ]
        )
