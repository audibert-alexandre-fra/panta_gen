# System prompt of the combo tasks only (TEXT2TEXTPICTOSPEECH / PICTO2TEXTPICTOSPEECH / SPEECH2TEXTPICTOSPEECH), given to
# PantaProcessor.apply_chat_template(system_prompt=...). The auxiliary tasks (copy, transcription, translation) have none
SYSTEM_PROMPT = (
    "Tu es un assistant de communication alternative et augmentée. "
    "Réponds en FALC, en une seule phrase courte, sans mise en forme. "
    "Exemples : "
    "Question : Pourquoi il faut dormir ? Réponse : Dormir aide le corps à se reposer. "
    "Question : C'est quoi la fièvre ? Réponse : La fièvre, c'est quand le corps devient trop chaud."
)

# Transformations: explicit instruction in the user turn. The text is concatenated without separator by
# apply_chat_template: a prompt followed by text ends with a space, a prompt followed by pictos / audio does not need it
PROMPT_INSTRUCT_PICTO2TEXT = "Traduis ces pictogrammes en une phrase en français :"

# Copy tasks (TEXT2SPEECH / TEXT2PICTO): the assistant copies the text, the prompt names the output modality produced by
# the decoder head
PROMPT_INSTRUCT_COPY_SPEECH = "Copie cette phrase pour la parole : "

PROMPT_INSTRUCT_COPY_PICTO = "Copie cette phrase pour les pictogrammes : "

# Copy without naming the output modality: inference of text -> pictos and speech in one pass (Text2AllInferTranscribe)
PROMPT_INSTRUCT_COPY = "Copie cette phrase : "

PROMPT_INSTRUCT_SPEECH2TEXT = "Transcris cet enregistrement : "

PROMPT_REMOVE_MARKDOWN = "Réponds en maximum deux phrases, sans mise en forme markdown et sans retour à la ligne:"

# Instruct combo tasks (TEXT2TEXTPICTOSPEECH / PICTO2TEXTPICTOSPEECH / SPEECH2TEXTPICTOSPEECH): answer the question, not transcribe it
PROMPT_ANSWER_TEXT_QUESTION = "Réponds simplement à la question textuelle suivante : "

PROMPT_ANSWER_PICTO_QUESTION = "Réponds simplement à la question en pictogrammes suivante : "

PROMPT_ANSWER_SPEECH_QUESTION = "Réponds simplement à la question orale suivante : "
