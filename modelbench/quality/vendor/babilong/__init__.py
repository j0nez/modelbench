# Vendored from booydar/babilong, babilong/metrics.py (whole), babilong/prompts.py (the templates,
# `get_formatted_input` and the qa1-qa5 entries of DEFAULT_PROMPTS) and babilong/babilong_utils.py
# (NoiseInjectionDataset's placement of facts, ported below as `inject`) (main @ 7a6efee29f5c, 2026-06-01), Apache
# License 2.0: see LICENSE beside this file. Changes by modelbench, in `inject` only: it works on sentences instead of
# token lists (modelbench sizes the noise by the server's own token count) and takes a random.Random; the noise is
# public-domain prose given by the caller instead of PG19. Everything above `inject` is verbatim.
# ruff: noqa
import itertools


TASK_LABELS = {'qa1': ['bathroom', 'bedroom', 'garden', 'hallway', 'kitchen', 'office'],
               'qa2': ['bathroom', 'bedroom', 'garden', 'hallway', 'kitchen', 'office'],
               'qa3': ['bathroom', 'bedroom', 'garden', 'hallway', 'kitchen', 'office'],
               'qa4': ['bathroom', 'bedroom', 'garden', 'hallway', 'kitchen', 'office'],
               'qa5': ['Bill', 'Fred', 'Jeff', 'Mary', 'apple', 'football', 'milk'],
               'qa6': ['no', 'yes'],
               'qa7': ['none', 'one', 'three', 'two'],
               'qa8': ['apple', 'football', 'milk', 'nothing'],
               'qa9': ['no', 'yes'],
               'qa10': ['maybe', 'no', 'yes'],
               'qa11': ['bathroom', 'bedroom', 'garden', 'hallway', 'kitchen', 'office'],
               'qa12': ['bathroom', 'bedroom', 'garden', 'hallway', 'kitchen', 'office'],
               'qa13': ['bathroom', 'bedroom', 'garden', 'hallway', 'kitchen', 'office'],
               'qa14': ['bedroom', 'cinema', 'kitchen', 'office', 'park', 'school'],
               'qa15': ['cat', 'mouse', 'sheep', 'wolf'],
               'qa16': ['gray', 'green', 'white', 'yellow'],
               'qa17': ['no', 'yes'],
               'qa18': ['no', 'yes'],
               'qa19': ['e,e', 'e,n', 'e,s', 'n,e', 'n,n', 'n,w', 's,e', 's,s', 's,w', 'w,n', 'w,s', 'w,w'],
               'qa20': ['bedroom', 'bored', 'garden', 'hungry', 'kitchen', 'thirsty', 'tired']
               }


def preprocess_output(output):
    output = output.lower()
    # take only the first sentence from output
    output = output.split('.')[0]
    # filter responses when model tries to generate examples
    output = output.split('<context>')[0]
    output = output.split('<example>')[0]
    output = output.split('Question')[0]
    return output


def compare_answers(target, output, question, task_labels):
    output = preprocess_output(output)
    target = target.lower()
    task_labels = {label.lower() for label in task_labels}

    # extract labels that were mentioned in the question
    labels_in_question = {label for label in task_labels if label in question.lower()}
    # extract labels that were mentioned in the model output
    labels_in_output = {label for label in task_labels if label in output}
    # filter labels in the output to exclude mentioned in the question
    # mentions in questions are never targets
    labels_in_output = labels_in_output - labels_in_question

    # check if the target is the only prediction
    if ',' in target and len(target) > 3:
        # if target contains multiple subtargets in qa8
        subtargets = target.split(',')
        num_subtargets = len(subtargets)
        if all([t in labels_in_output for t in subtargets]) and len(labels_in_output) == num_subtargets:
            return True
    else:
        if target in labels_in_output and len(labels_in_output) == 1:
            return True

    return False


TASK_TEMPLATE = '{instruction}\n\n{examples}\n\n{post_prompt}'
USER_TEMPLATE = '<context>\n{context}\n</context>\n\nQuestion: {question}'
DEFAULT_TEMPLATE = f'{TASK_TEMPLATE}\n\n{USER_TEMPLATE}'


def get_formatted_input(context, question, examples, instruction, post_prompt, template=DEFAULT_TEMPLATE):
    # instruction - task instruction
    # examples - in-context examples
    # post_prompt - any additional instructions after examples
    # context - text to use for qa
    # question - question to answer based on context
    formatted_input = template.format(instruction=instruction, examples=examples, post_prompt=post_prompt,
                                      context=context.strip(), question=question)
    return formatted_input.strip()


DEFAULT_PROMPTS = {'qa1': {'instruction': 'I will give you context with the facts about positions of different persons hidden in '
                        'some random text and a question. You need to answer the question based only on the '
                        'information from the facts. If a person was in different locations, use the latest '
                        'location to answer the question.',
         'examples': '<example>\n'
                     'Charlie went to the hallway. Judith come back to the kitchen. Charlie travelled to balcony. '
                     'Where is Charlie?\n'
                     'Answer: The most recent location of Charlie is balcony.\n'
                     '</example>\n'
                     '\n'
                     '<example>\n'
                     'Alan moved to the garage. Charlie went to the beach. Alan went to the shop. Rouse travelled '
                     'to balcony. Where is Alan?\n'
                     'Answer: The most recent location of Alan is shop.\n'
                     '</example>',
         'post_prompt': 'Always return your answer in the following format: The most recent location of ’person’ '
                        'is ’location’. Do not write anything else after that.'},
 'qa2': {'instruction': 'I give you context with the facts about locations and actions of different persons hidden '
                        'in some random text and a question.You need to answer the question based only on the '
                        'information from the facts.\n'
                        'If a person got an item in the first location and travelled to the second location the '
                        'item is also in the second location. If a person dropped an item in the first location '
                        'and moved to the second location the item remains in the first location.',
         'examples': '<example>\n'
                     'Charlie went to the kitchen. Charlie got a bottle. Charlie moved to the balcony. Where is '
                     'the bottle?\n'
                     'Answer: The bottle is in the balcony.\n'
                     '</example>\n'
                     '<example>\n'
                     'Alan moved to the garage. Alan got a screw driver. Alan moved to the kitchen. Where is the '
                     'screw driver?\n'
                     'Answer: The screw driver is in the kitchen.\n'
                     '</example>',
         'post_prompt': 'Always return your answer in the following format: The ’item’ is in ’location’. Do not '
                        'write anything else after that.'},
 'qa3': {'instruction': 'I give you context with the facts about locations and actions of different persons hidden '
                        'in some random text and a question. You need to answer the question based only on the '
                        'information from the facts.\n'
                        'If a person got an item in the first location and travelled to the second location the '
                        'item is also in the second location. If a person dropped an item in the first location '
                        'and moved to the second location the item remains in the first location.',
         'examples': '<example>\n'
                     'John journeyed to the bedroom. Mary grabbed the apple. Mary went back to the bathroom. '
                     'Daniel journeyed to the bedroom. Daniel moved to the garden. Mary travelled to the kitchen. '
                     'Where was the apple before the kitchen?\n'
                     'Answer: Before the kitchen the apple was in the bathroom.\n'
                     '</example>\n'
                     '<example>\n'
                     'John went back to the bedroom. John went back to the garden. John went back to the kitchen. '
                     'Sandra took the football. Sandra travelled to the garden. Sandra journeyed to the bedroom. '
                     'Where was the football before the bedroom?\n'
                     'Answer: Before the bedroom the football was in the garden.\n'
                     '</example>',
         'post_prompt': 'Always return your answer in the following format: Before the $location_1$ the $item$ was '
                        'in the $location_2$. Do not write anything else after that.'},
 'qa4': {'instruction': 'I will give you context with the facts about different people, their location and '
                        'actions, hidden in some random text and a question. You need to answer the question based '
                        'only on the information from the facts.',
         'examples': '<example>\n'
                     'The hallway is south of the kitchen. The bedroom is north of the kitchen. What is the '
                     'kitchen south of?\n'
                     'Answer: bedroom\n'
                     '</example>\n'
                     '<example>\n'
                     'The garden is west of the bedroom. The bedroom is west of the kitchen. What is west of the '
                     'bedroom?\n'
                     'Answer: garden\n'
                     '</example>',
         'post_prompt': 'Your answer should contain only one word - location. Do not write anything else after '
                        'that.'},
 'qa5': {'instruction': 'I will give you context with the facts about locations and their relations hidden in some '
                        'random text and a question. You need to answer the question based only on the information '
                        'from the facts.',
         'examples': '<example>\n'
                     'Mary picked up the apple there. Mary gave the apple to Fred. Mary moved to the bedroom. Bill '
                     'took the milk there. Who did Mary give the apple to?\n'
                     'Answer: Fred\n'
                     '</example>\n'
                     '<example>\n'
                     'Jeff took the football there. Jeff passed the football to Fred. Jeff got the milk there. '
                     'Bill travelled to the bedroom. Who gave the football?\n'
                     'Answer: Jeff\n'
                     '</example>\n'
                     '<example>\n'
                     'Fred picked up the apple there. Fred handed the apple to Bill. Bill journeyed to the '
                     'bedroom. Jeff went back to the garden. What did Fred give to Bill?\n'
                     'Answer: apple\n'
                     '</example>',
         'post_prompt': 'Your answer should contain only one word. Do not write anything else after that. Do not '
                        'explain your answer.'}}


def inject(facts, noise, start_pct, end_pct, rng):
    """NoiseInjectionDataset.__getitem__'s placement: each fact goes before a noise sentence whose start lies in
    [start_pct, end_pct) of the noise (measured in characters here, in tokens there), at positions drawn with
    replacement and sorted, so the facts keep their order; the noise sentences and facts joined by spaces."""
    total = sum(len(s) for s in noise)
    facts_len = sum(len(f) for f in facts)
    task_start_ind, task_end_ind = int(total * start_pct), int(total * end_pct)
    possible_positions, current_length = [], 0
    for i, text in enumerate(noise):
        if (current_length >= task_start_ind) and (current_length < task_end_ind - facts_len):
            possible_positions.append(i)
        current_length += len(text)
    if not possible_positions:  # facts too long for the window (babilong raises): the window's first position
        starts = itertools.accumulate((len(s) for s in noise), initial=0)
        possible_positions = [next((i for i, at in enumerate(starts) if at >= task_start_ind), len(noise))]
    fact_positions = sorted(rng.choice(possible_positions) for _ in facts)
    updated_sample = [[] for _ in range(len(noise) + 1)]
    for fact, pos in zip(facts, fact_positions):
        updated_sample[pos].append(fact)
    for i, s in enumerate(noise):
        updated_sample[i].append(s)
    return " ".join(s for group in updated_sample for s in group)
