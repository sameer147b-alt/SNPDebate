from typing import List
from pydantic import BaseModel, Field

class ClaimModel(BaseModel):
    criterion: str = Field(description="The ACMG criterion being evaluated, e.g., 'PM2', 'BA1'.")
    argument: str = Field(description="The biological reasoning and context behind applying this criterion.")
    grounding_keys: List[str] = Field(
        description="The exact JSON paths from the API payload that ground this claim. Must exactly match payload paths."
    )

    class Config:
        extra = "forbid"

class TurnResponse(BaseModel):
    claims: List[ClaimModel] = Field(description="The list of claims forming the argument for this turn.")

    class Config:
        extra = "forbid"
