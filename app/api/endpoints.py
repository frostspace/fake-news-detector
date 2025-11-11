from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import os
import json
import base64
from dotenv import load_dotenv
from groq import Groq

# Load env
load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

app = FastAPI()

# response schema
class VerificationRequest(BaseModel):
    image_base64: str

# endpoint for News verification
@app.post("/verify-news")
async def verify_news(request: VerificationRequest):
    try:
        # Instructions for fake news detection
        instructions = """You are a professional fact-checker and misinformation analyst with a balanced perspective. Your task is to analyze news content, articles, or images and determine if they contain fake news, misinformation, or appear to be genuine. Approach each analysis fairly, without bias, and consider the full context.

While there are indicators of potential fake news, many legitimate news stories can have unusual presentation. Be careful not to label content as fake based on just a few criteria - multiple strong signals should be present.

Signs that might indicate fake news (but require multiple factors to make a determination):
1. Sensational or emotionally charged headlines designed to provoke strong reactions
2. Lack of credible sources or citations for claims
3. Poor grammar, spelling errors, or unprofessional writing quality
4. Images that appear manipulated, stock photos used out of context, or mismatched metadata
5. Claims that seem too good/bad to be true or contradict well-established facts
6. Content promoting conspiracy theories or unverified claims
7. Timing that suggests coordinated disinformation campaigns
8. Lack of corroboration from multiple independent sources
9. Anonymous sources or unverifiable attributions

Important considerations for LEGITIMATE news:
- Breaking news might initially lack full corroboration but can be legitimate
- Investigative journalism often uses anonymous sources appropriately
- Some stories have unusual presentation but are factually accurate
- Satirical or opinion pieces might appear sensational but are clearly labeled
- Cultural or regional news might seem unfamiliar but be authentic
- When evidence is mixed, give the content the benefit of the doubt
- Always consider the source credibility and publication context

Analyze the provided news content/image and return your verdict in the JSON format with the following fields:
- chancesOfBeingFake: percentage as string (e.g. '75%' - use values below 50% for likely legitimate news)
- verdict: either 'Fake' or 'Real'
- why: detailed reasoning explaining your conclusion, including both suspicious indicators AND potential explanations for authentic reporting"""

        # Set up messages with only user role (no system message)
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": f"{instructions}\n\nAnalyze this news content/image and determine if it contains fake news or misinformation, giving the benefit of doubt when evidence is mixed:"
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{request.image_base64}"
                        }
                    }
                ]
            }
        ]

        completion = client.chat.completions.create(
            model="meta-llama/llama-4-maverick-17b-128e-instruct",
            messages=messages,
            temperature=0,  # 0 creativity for more consistent results
            max_completion_tokens=1024,
            top_p=1,
            response_format={"type": "json_object"},  # Ensure JSON output
            stream=False,
            stop=None,
        )

        analysis = completion.choices[0].message.content if completion.choices else None
        if analysis:
            try:
                # Parse JSON directly (no need for code block cleaning with response_format)
                analysis_json = json.loads(analysis)
                
                # Ensure all required fields are present
                if not all(k in analysis_json for k in ["chancesOfBeingFake", "verdict", "why"]):
                    raise ValueError("Missing required fields in response")
                    
                return analysis_json
            except Exception as json_err:
                # If parsing still fails somehow, return the raw text with an error indicator
                return {
                    "chancesOfBeingFake": "unknown",
                    "verdict": "Error",
                    "why": f"Failed to parse AI response. Raw output: {analysis}"
                }
        else:
            raise HTTPException(status_code=500, detail="Verification failed, please try again")

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error during verification: {e}")

