import os
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
from huggingface_hub import login
import json
import process_pdf

print("CUDA available:", torch.cuda.is_available())
print("CUDA device count:", torch.cuda.device_count())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))



login(token="hf_token") # add token here

model_name = "meta-llama/Llama-3.1-8B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(model_name)

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16,
    device_map="auto"

)

def chunk_text(text, chunk_size=4000):

    chunks = []

    for i in range(
        0,
        len(text),
        chunk_size
    ):
        chunks.append(
            text[i:i+chunk_size]
        )

    return chunks





def find_survey_sections(chunk):

    prompt = f"""
You are analyzing an academic paper.

Determine whether this text contains survey questions.

Text:

{chunk}


Return JSON:

{{
"contains_survey_information": true/false,
"relevant_excerpt": ""
}}
"""

    return generate_response(prompt)

def generate_response(prompt):

    messages = [
        {
            "role": "user",
            "content": prompt
        }
    ]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(
        text,
        return_tensors="pt"
    ).to(model.device)

    outputs = model.generate(
        **inputs,
        max_new_tokens=2000,
        temperature=0,
        do_sample=False
    )

    generated = outputs[0][inputs.input_ids.shape[1]:]

    response = tokenizer.decode(
        generated,
        skip_special_tokens=True
    )

    return response


def extract_survey_questions(section_text):

    prompt = f"""
You are analyzing an academic research paper with survey questions.
Extract survey questions from the given text verbatim, with no modifications, and return them in a JSON format as follows:
Text:\n{section_text}
{{
"survey_questions": [
"example1",
"example2"
]   

}}

If there are no survey questions in the text, return an empty list for "survey_questions".
"""

    response = generate_response(prompt)

    try:
        return json.loads(response)

    except:
        return {
            "survey_questions": [],
            "raw_response": response
        }


def question_check(question_text):
    prompt = f"""
You are analyzing an academic research paper with survey questions.
Given the following survey question, determine whether it is related to technology, AI, or similar topics.
If it is, return true, otherwise return false. Only return the word true or false, with no additional text.
Survey Question:
{question_text}
"""
    response = generate_response(prompt)
    r = response.strip().lower().rstrip(".")

    if r == "true":
        return 1
    elif r == "false":
        return 0
    else:
        return -1


def get_provenance(question_text, paper_text):
    prompt = f"""
You are analyzing an academic research paper with survey questions.
Given the following survey question, find the source of this question according to the provided text.
Answer using the following guide.
1 -Author developed
The authors state that the survey question or instrument was developed for the current study. The authors may not state this explicitly, but it is likely implied if they do not mention that the survey question was taken directly or adapted from another study or survey instrument. That is, you will probably code 1) if 2) and 3) below do not apply.
2 -Taken directly from an existing survey instrument
The authors state that the survey question or instrument was directly taken from an existing survey instrument, scale, index, or prior paper.
3 -Adapted from an existing survey instrument
The authors state that the survey question or instrument was adapted, modified, or based on an existing survey instrument, scale, index, or prior paper.
4 -Other
The authors provide a different explanation for the source of the survey question or instrument.
After determining the source, provide the DOI or citation of the source if it is available in the text.
Answer using the following JSON format:
{{
    "provenance": 1/2/3/4,
    "source_text": "text from the paper that supports your answer"
}}
If you chose 1, fill the "source_text" field with "N/A".
Otherwise, if the source DOI can not be found, put "not provided" in the source_text field.
Survey Question:
{question_text}
Paper Text:
{paper_text}
"""
    response = generate_response(prompt)
    return response


def get_tech_scope(question_text, paper_text):
    prompt = f"""
You are analyzing an academic research paper with survey questions.
Given the following survey question, determine the technology scope of this question according to the provided text.
Answer using the following guide.
1) AI or automation generally, without mentioning anything more specific
If the question wording does not involve any categorization or classification of the task that the AI would or does perform or the purpose/context, it should be classified as 1. Some survey questions ask about opinions of AI generally, such as: “When thinking about society generally, do you think the benefits of AI outweigh the risks?”

2) Domain Artificial Intelligence, or ‘Narrow’ AI
If the question references a specific type of AI or a specific context/purpose for AI, it should be classified as 2.
Refers to AI systems designed and trained for a specific task. Examples include virtual personal assistants like Siri or Alexa, image and facial recognition systems, self-driving cars, automated surgeons, or chatbots. May also refer to AI systems deployed for specific purposes or in specific contexts. Examples include AI tools for student learning or automated decision systems for government agency programs.
If the question wording specifically categorizes and narrows down the task that the AI would or does perform, or the context in which it would be deployed, it should be classified as 2.

3) ‘Strong’ AI, AGI, advanced or human-level AI
If the question specifically mentions strong AI, artificial general intelligence (AGI), superintelligence, the singularity, or other related concepts, it should be classified as 3. 
Refers to a machine that can perform any intellectual task that a human being can and/or is expected to mimic (or exceed) human consciousness. It can understand, learn, and apply knowledge in different domains, reason through problems, have consciousness, and even possess emotional understanding.

4) Other: Please specify
May include questions just asking about technology generally                                                 
5) Technology not identified
Answer using the following JSON format:
{{
    "tech_scope": 1/2/3/4/5
}}
Survey Question:
{question_text}
Paper Text:
{paper_text}
"""
    response = generate_response(prompt)
    return response

def get_response_construct(question_text, paper_text):
    prompt = f"""
You are analyzing an academic research paper with survey questions.
Given the following survey question, determine the response construct of this question according to the provided text.
In other words, determine which of these constructs the survey question is measuring. If the survey question is measuring more than one construct, choose the one that is most relevant to the research question of the paper.
Answer using the following guide.
1) Attitude
An individual's overall positive or negative evaluation, trust, liking, or disliking of an object, person, event, or idea (e.g., "On a scale of 1-7, how favorably do you view autonomous vehicles?")
2) Belief
A subjective truth held by an individual; What someone thinks or accepts as true or plausible, whether it is factual or not. Beliefs often form the foundation for attitudes (e.g., “On a scale of 1-7, how much do you believe that using autonomous vehicles can help reduce environmental pollution?").
3) Affect or emotions
An individual's feelings, mood, and emotional responses toward an object, person, event, or idea; Immediate responses that don't necessarily require cognition (e.g., "On a scale of 1-7, How does driving an autonomous vehicle make you feel? (Excited (1) - Anxious (7)")
4) Behaviors (or Behavioral intentions)
Observable actions taken by individuals or an individual's perceived likelihood or subjective probability that they will engage in a given behavior (e.g., "In a 4-point scale, how likely are you to purchase an autonomous vehicle in the next year? (Very likely, Somewhat likely, Neutral, Somewhat unlikely, Very unlikely)")

5) Knowledge, understanding, or awareness
An individual's level of familiarity or knowledge with basic facts about the given system, processes, actors, environment, or entity (e.g., “On a scale of 1-5, to what extent do you agree with the following statement: “I have sufficient understanding of AI and how it works across domains.””; “Do you know who was elected as your local area's mayor this year? (Yes (1) - No (2)”)

6) Usage/frequency
The frequency or amount of an individual’s use of or interaction with a given technology, system, or service (e.g., “Could you tell me how often you interact with your AI friend?”).

7) Other: Please specify

Answer using the following JSON format:
{{
    "response_construct": 1/2/3/4/5/6/7
}}
Survey Question:
{question_text}
Paper Text:
{paper_text}
"""
    response = generate_response(prompt)
    return response

def get_response_construct(question_text, paper_text):
    prompt = f"""
You are analyzing an academic research paper with survey questions.
Given the following survey question, determine the response construct of this question according to the provided text.
In other words, determine which of these constructs the survey question is measuring. If the survey question is measuring more than one construct, choose the one that is most relevant to the research question of the paper.
Answer using the following guide.
1) Attitude
An individual's overall positive or negative evaluation, trust, liking, or disliking of an object, person, event, or idea (e.g., "On a scale of 1-7, how favorably do you view autonomous vehicles?")
2) Belief
A subjective truth held by an individual; What someone thinks or accepts as true or plausible, whether it is factual or not. Beliefs often form the foundation for attitudes (e.g., “On a scale of 1-7, how much do you believe that using autonomous vehicles can help reduce environmental pollution?").
3) Affect or emotions
An individual's feelings, mood, and emotional responses toward an object, person, event, or idea; Immediate responses that don't necessarily require cognition (e.g., "On a scale of 1-7, How does driving an autonomous vehicle make you feel? (Excited (1) - Anxious (7)")
4) Behaviors (or Behavioral intentions)
Observable actions taken by individuals or an individual's perceived likelihood or subjective probability that they will engage in a given behavior (e.g., "In a 4-point scale, how likely are you to purchase an autonomous vehicle in the next year? (Very likely, Somewhat likely, Neutral, Somewhat unlikely, Very unlikely)")

5) Knowledge, understanding, or awareness
An individual's level of familiarity or knowledge with basic facts about the given system, processes, actors, environment, or entity (e.g., “On a scale of 1-5, to what extent do you agree with the following statement: “I have sufficient understanding of AI and how it works across domains.””; “Do you know who was elected as your local area's mayor this year? (Yes (1) - No (2)”)

6) Usage/frequency
The frequency or amount of an individual’s use of or interaction with a given technology, system, or service (e.g., “Could you tell me how often you interact with your AI friend?”).

7) Other: Please specify

Answer using the following JSON format:
{{
    "response_construct": 1/2/3/4/5/6/7
}}
Survey Question:
{question_text}
Paper Text:
{paper_text}
"""
    response = generate_response(prompt)
    return response

def get_response_measurement(question_text, paper_text):
    prompt = f"""
You are analyzing an academic research paper with survey questions.
Given the following survey question, determine the response measurement of this question according to the provided text. 
In other words, determine the medium through which the responses to the survey question are being measured.
There should only be one answer.
Answer using the following guide.

1) Binary choice
Yes/No, True/False, Agree/Disagree, etc.

2) Multiple choice
Respondents select one (or more, in "multi-select" questions) from a list of options. These options do not have any hierarchy or rank involved.

3) Open-ended
Respondents provide their answers in their own words, without any pre-set options. The responses can be numerics, short text responses, or long essay type responses.

4) Likert scale:
Typically a 4, 5, or 7-point scale where respondents indicate their level of agreement or disagreement with a statement (e.g., Strongly Disagree to Strongly Agree).
A rank-ordered categorical variable

5) Semantic differential scale
Uses opposites (e.g., Good/Bad, Useful/Useless) and respondents rate a concept along a continuum between these opposites.
6) Bogardus Social Distance Scale
Measures respondents' willingness to participate in social relations with members of diverse social groups.
7) Rank order scale
Respondents rank order a set of items in accordance with some criterion (e.g., from most liked to least liked).
8) Constant sum
Respondents allocate a constant sum of units (like 100 points) across a set of attributes based on their importance or relevance.
9) Feeling thermometer scale
Respondents rate their feelings towards a particular object, person, or group on a scale, typically ranging from 0 (very cold or unfavorable) to 100 (very warm or favorable).

10) Other: Please specify


Answer using the following JSON format:
{{
    "response_measurement": 1/2/3/4/5/6/7/8/9/10
}}
Survey Question:
{question_text}
Paper Text:
{paper_text}
"""
    response = generate_response(prompt)
    return response

def get_response_option_number(question_text, paper_text, response_measurement):
    prompt = f"""
You are analyzing an academic research paper with survey questions.
Given the following survey question, determine the number of options provided to respondents for answering this question according to the provided text.
There should only be one answer.
Answer using the following guide.

If Response Measurement== 1: 2
If Response Measurement== 3, 10: Type NA.
If Response Measurement== 2, 4, 5, 6: Indicate the number of response options provided to the respondents. For instance, in the Semantic Differential Scale example mentioned earlier, the number of response choices is 7. If the paper states that they used a '5-point scale that ranges from Strongly Disagree to Strongly Agree,' then the number of response choices for this item is 5.
If Response Measurement== 7: Indicate the number of ranks the respondent was required to assign. For instance, in the Rank Order Scale example mentioned earlier, the number of response choices is 4.
If Response Measurement== 8: In the form of a fraction, write down (i) the constant sum of units that respondents must allocate across categories (e.g., 100, as shown in the example image) in the denominator, and (ii) the number of categories to which respondents allocate the constant sum (e.g., 4 categories as shown in the example image: Essentials, Entertainment, Utilities, Other) in the numerator. In other words, for the constant sum example provided earlier, the Response Choice is 4/100.
If Response Measurement== 9: Indicate the possible range of the feeling thermometer scale used in the study, using a hyphen. For instance, in the feeling thermometer scale example mentioned earlier, the Response Choice is 0-100.

If the given paper or poll does not provide any information about the number of response options, then type Not Provided.


Answer using the following JSON format:
{{
    "response_option_number": numerical answer/NA/Not Provided/range
}}
Survey Question:
{question_text}
Paper Text:
{paper_text}
Response Measurement:
{response_measurement}
"""
    response = generate_response(prompt)
    return response

def get_response_option_wording(question_text, paper_text, response_measurement):
    prompt = f"""
You are analyzing an academic research paper with survey questions.
Given the following survey question, determine the exact wording of the response options provided to respondents for answering this question according to the provided text.
Do not modify the wording in any way. If the paper does not provide any information about the response options, then type Not Provided.
Answer using the following guide.

Record the specific wording of each response option given to the survey respondents, separating each option with commas. Below are some examples for each Response Type.

If Response Measurement== 1: Yes, No
If Response Measurement== 2: Government, International Organization, Technology Companies, Don’t Know
If Response Measurement== 4 or 6: 
When the full Likert scale was provided: Strongly agree, Somewhat agree, Neither agree nor disagree, Somewhat disagree, Strongly disagree
When only two extremes were provided: Strongly agree, Strongly disagree (record exactly as provided; do not add numbers and missing categories)
If Response Measurement== 5: Separate the opposites with vs. and each pair of opposites with commas. For example: Bad vs. Good, Cruel vs. Kind, Unpleasant vs. Pleasant, Unfair vs. Fair, Dirty vs. Clean, Negative vs. Positive, Foolish vs. Wise 

If Response Measurement== 7: Type the set of items. Separate each item with commas.
If Response Measurement== 8: Type the set of attributes. Separate each attribute with commas.
If Response Measurement== 3, 9, or 10: Type NA

Answer using the following JSON format:
{{
    "response_option_wording": "exact wording of the response options"
}}
Survey Question:
{question_text}
Paper Text:
{paper_text}
Response Measurement:
{response_measurement}
"""
    response = generate_response(prompt)
    return response

def get_dont_knows(question_text, paper_text):
    prompt = f"""
You are analyzing an academic research paper with survey questions.
Given the following survey question, determine whether the survey question provides a "Don't Know" or "Not Sure" option for respondents to select according to the provided text.
If the paper does not provide any information about the response options, then type Not Provided.
Answer using the following guide.

If Response Measurement== 3: Type NA.
If Response Measurement != 3:
1) There was “Don’t Know,” “Not Sure,” “Not Applicable,” or other types of options provided in the Response Options that respondents could choose if they were not sure what to say for a given question. This is only possible in the Response Measurements that involve distinct items to choose from, rather than open-ended responses. Note that options like "Neither" or "Neither Support Nor Oppose" do not count as responses indicating respondents' uncertainty.
2) There was NO “Don’t Know,” “Not Sure,” “Not Applicable,” or other types of options provided in the Response Options that respondents could choose if they were not sure what to say for a given question.

If the given paper or poll does not provide any information about whether the Don’t Know or Not Sure option was given, type Not Provided.
Note: 
When the full set of response options is listed, and there is no additional note indicating that a don’t know/not sure option was included, the absence of that should be coded as 2. “Not Provided” should only be used when the paper or poll does not provide response option wording or any information to determine whether a don’t know/not sure option was included.
For example, if the listed response options are “Strongly support,” “Somewhat support,” “Somewhat oppose,” and “Strongly oppose,” and there is no additional note indicating that a don’t know/not sure option was included, code the case as 2.


Answer using the following JSON format:
{{
    "dont_know": 1/2/Not Provided/NA
}}
Survey Question:
{question_text}
Paper Text:
{paper_text}
"""
    response = generate_response(prompt)
    return response

def get_comp_index(question_text, paper_text):

    # needs lookback to code similar to codebook, or to query whole paper for all composite indeces. come back to this.
    # also need to code construction and reliability of the composite index, if applicable.
    prompt = f"""
You are analyzing an academic research paper with survey questions.
Given the following survey question, determine whether the paper provides a composite index or scale for the survey question according to the provided text.

If the paper does not provide any information about a composite index or scale for this question, return an empty answer.
Answer using the following guide.



Answer using the following JSON format:
{{
    "composite_index": number/empty answer
}}
Survey Question:
{question_text}
Paper Text:
{paper_text}
"""
    response = generate_response(prompt)
    return response





def code_question(question_text):
    # call all functions here to code the question
    question_check_result = question_check(question_text)
    if question_check_result == 0:
        return {
            "question_text": question_text,
            "is_tech_related": False,
            "provenance": None,
            "tech_scope": None,
            "response_construct": None,
            "response_measurement": None,
            "response_option_number": None

        }
    # question_provenance = get_provenance(question_text, paper_text)
    tech_scope = get_tech_scope(question_text, paper_text)
    response_construct = get_response_construct(question_text, paper_text)
    response_measurement = get_response_measurement(question_text, paper_text)
    response_option_number = get_response_option_number(question_text, paper_text, response_measurement)
    response_option_wording = get_response_option_wording(question_text, paper_text, response_measurement)
    response_dont_know = get_dont_knows(question_text, paper_text)

    return {
        "question_text": question_text,
        "is_tech_related": True,
        "provenance": None,
        "tech_scope": tech_scope,
        "response_construct": response_construct,
        "response_measurement": response_measurement,
        "response_option_number": response_option_number,
        "response_option_wording": response_option_wording,
        "dont_know": response_dont_know
    }





if __name__ == "__main__":

    paper_text = process_pdf.extract_text_from_pdf("D0095__paper.pdf")

    questions = extract_survey_questions(paper_text)
    question_coding = code_question(questions["survey_questions"][0])
