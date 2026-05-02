from pydantic import BaseModel, Field

class QueryRequest(BaseModel):
    question: str= Field(..., description="The question to ask the chatbot")