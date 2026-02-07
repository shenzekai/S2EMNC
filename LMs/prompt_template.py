def get_template_by_dataset(dataset_name):
    ## a prompt can be described as template_l+text_data+template_r
    ## template_l would used in pretrain
    ## template_r used for infer on downstream task
    ## pretrain and downstream task share same template_l
    if (dataset_name == 'arxiv_2025'):
        template_l = "Here is a paper title and abstract: \n\n"
        template_r = (
            "Question: Which arXiv subject categories apply to this paper? "
            "Choose all that apply from the canonical list below and return a comma-separated list of exact labels, nothing else.\n"
            "Canonical list: [cs.AI,cs.CL,cs.CC,cs.CE,cs.CG,cs.GT,cs.CV,cs.CY,cs.CR,cs.DS,cs.DB,cs.DL,cs.DM,cs.DC,cs.ET,cs.FL,cs.GL,cs.GR,cs.AR,cs.HC,cs.IR,cs.IT,cs.LO,cs.LG,cs.MS,cs.MA,cs.MM,cs.NI,cs.NE,cs.OS,cs.OH,cs.PF,cs.PL,cs.RO,cs.SI,cs.SE,cs.SD,cs.SC]\n"
            "Strict: output only the labels."
        )
    elif (dataset_name == 'delve'):
        template_l = "Here is a paper title and abstract: n\n"
        template_r = (
            "Question: Which subject categories apply to this paper? "
            "Choose all that apply from the canonical list below and return a comma-separated list of exact labels, nothing else.\n"
            "Canonical list: [information retrieval,NLP,clustering,bioinformatics,optimization,privacy,time series,graph mining,supervised learning,multi-label,feature selection,rule learning,semi-supervised learning,agents,recommendation,unsupervised learning,dimensionality reduction,neural networks,online learning,computer vision]\n"
            "Strict: output only the labels'."
        )
    elif (dataset_name == 'yelp'):
        template_l = "It is a user on Reddit, and his last 3 posts are: \n\n"
        template_r = ".\n\nQuestion: Based on the given posts, the style of this user is \"___\" (answer in one word).\nAnswer: \""
    else:
        raise ValueError(
            "Template of this dataset is not registered. "
            "Please modify prompt_config.py."
        )

    return template_l, template_r
