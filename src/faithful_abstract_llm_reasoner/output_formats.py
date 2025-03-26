
from pydantic import BaseModel, Field
import re


class JustifiedAnswer(BaseModel):
    """An answer to a question, with justification."""
    
    question: str = Field( description="The question asked")
    answer: str = Field(description="The answer to the question")
    justification: str = Field(description="The justification for the answer")

    def match_label(self, label: str) -> bool:
        return self.answer.strip().lower() == str(label).strip().lower()
    
    def __str__(self):
        return f"JustifiedAnswer(question={self.question}, answer={self.answer}, justification={self.justification})"
    
    @classmethod
    def from_string(cls, string: str):
        match = re.match(r"JustifiedAnswer\(question=(?P<question>.+), answer=(?P<answer>.+), justification=(?P<justification>.+)\)", string, re.DOTALL)
        if match is None:
            raise ValueError(f"Could not parse string: {string}")
        return cls(**match.groupdict())


OUTPUTS_FORMATS = {
    "justified_answer": JustifiedAnswer
}