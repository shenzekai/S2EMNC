import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from transformers import PreTrainedModel, AutoModelForCausalLM, DataCollatorWithPadding
from transformers.modeling_outputs import TokenClassifierOutput
from core.utils import init_random_state


class BertClassifier(PreTrainedModel):
    def __init__(self, model, n_labels, dropout=0.0, seed=0, cla_bias=True, feat_shrink='', multi_label=True):
        super().__init__(model.config)
        self.bert_encoder = model
        self.dropout = nn.Dropout(dropout)
        self.feat_shrink = feat_shrink
        hidden_dim = model.config.hidden_size
        if multi_label:
            self.loss_func = nn.BCEWithLogitsLoss(reduction='mean')
        else:
            self.loss_func = nn.CrossEntropyLoss(
                label_smoothing=0.3, reduction='mean')

        if feat_shrink:
            self.feat_shrink_layer = nn.Linear(
                model.config.hidden_size, int(feat_shrink), bias=cla_bias)
            hidden_dim = int(feat_shrink)
        self.classifier = nn.Linear(hidden_dim, n_labels, bias=cla_bias)
        # self.classifier = F.sigmoid(nn.Linear(hidden_dim, n_labels, bias=cla_bias))
        init_random_state(seed)


    def forward(self,
                input_ids=None,
                attention_mask=None,
                labels=None,
                return_dict=None,
                preds=None):

        outputs = self.bert_encoder(input_ids=input_ids,
                                    attention_mask=attention_mask,
                                    return_dict=return_dict,
                                    output_hidden_states=True)
        # outputs[0]=last hidden state
        emb = self.dropout(outputs['hidden_states'][-1])
        # Use CLS Emb as sentence emb.
        cls_token_emb = emb.permute(1, 0, 2)[0]
        if self.feat_shrink:
            cls_token_emb = self.feat_shrink_layer(cls_token_emb)
        logits = self.classifier(cls_token_emb)
        # logits =F.sigmoid(self.classifier(cls_token_emb))
        if labels.shape[-1] == 1:
            labels = labels.squeeze()
        loss = self.loss_func(logits, labels)

        return TokenClassifierOutput(loss=loss, logits=logits)


class BertClaInfModel(PreTrainedModel):
    def __init__(self, model, emb, pred, feat_shrink='', multi_label=True):
        super().__init__(model.config)
        self.bert_classifier = model
        self.emb, self.pred = emb, pred
        self.feat_shrink = feat_shrink
        self.multi_label = multi_label
        if multi_label:
            self.loss_func = nn.BCEWithLogitsLoss(reduction='mean')
        else:
            self.loss_func = nn.CrossEntropyLoss(
                label_smoothing=0.3, reduction='mean')
    @torch.no_grad()
    def forward(self,
                input_ids=None,
                attention_mask=None,
                labels=None,
                return_dict=None,
                node_id=None):

        # Extract outputs from the model
        bert_outputs = self.bert_classifier.bert_encoder(input_ids=input_ids,
                                                         attention_mask=attention_mask,
                                                         return_dict=return_dict,
                                                         output_hidden_states=True)
        # outputs[0]=last hidden state
        emb = bert_outputs['hidden_states'][-1]
        # Use CLS Emb as sentence emb.
        cls_token_emb = emb.permute(1, 0, 2)[0]
        if self.feat_shrink:
            cls_token_emb = self.bert_classifier.feat_shrink_layer(
                cls_token_emb)
        logits = self.bert_classifier.classifier(cls_token_emb)

        # Save prediction and embeddings to disk (memmap)
        batch_nodes = node_id.cpu().numpy()
        self.emb[batch_nodes] = cls_token_emb.cpu().numpy().astype(np.float16)
        self.pred[batch_nodes] = logits.cpu().numpy().astype(np.float16)
        loss = None
        if labels is not None:
            if self.multi_label:
                loss = self.loss_func(logits, labels.float())
            else:
                if labels.shape[-1] == 1:
                    labels = labels.squeeze()
                loss = self.loss_func(logits, labels)
        # if labels.shape[-1] == 1:
        #     labels = labels.squeeze()
        # loss = self.loss_func(logits, labels)

        return TokenClassifierOutput(loss=loss, logits=logits)

class LlamaClassifier(PreTrainedModel):
    def __init__(self, base_model, n_labels, dropout=0.0, seed=0, cla_bias=True, feat_shrink=None, multi_label=True, pooling='last'):
        # base_model: AutoModelForCausalLM instance
        super().__init__(base_model.config)
        # print("🔖 Initializing LlamaClassifier with pooling:", base_model,base_model.model)
        self.llm = base_model
        self.dropout = nn.Dropout(dropout)
        self.feat_shrink = feat_shrink
        self.pooling = pooling  # 'first' | 'last' | 'mean'
        hidden_dim = base_model.config.hidden_size

        if multi_label:
            self.loss_func = nn.BCEWithLogitsLoss(reduction='mean')
        else:
            self.loss_func = nn.CrossEntropyLoss(label_smoothing=0.3, reduction='mean')

        if feat_shrink:
            self.feat_shrink_layer = nn.Linear(hidden_dim, feat_shrink, bias=cla_bias)
            # self.feat_shrink_layer = self.feat_shrink_layer.to(device=self.llm.lm_head.weight.device, dtype=self.llm.lm_head.weight.dtype)
            # self.llm.lm_head=self.feat_shrink_layer
            hidden_dim = feat_shrink


        self.classifier = nn.Linear(hidden_dim, n_labels, bias=cla_bias)

        # self.llm.lm_head = self.classifier
        try:
            from core.utils import init_random_state
            init_random_state(seed)
        except:
            pass


    def pool_hidden(self, last_hidden_state, attention_mask=None):
        # last_hidden_state: (batch, seq_len, hidden)
        if self.pooling == 'first':
            # use first token embedding (BOS)
            return last_hidden_state[:, 0, :]
        elif self.pooling == 'last':
            # use last non-padded token -> rely on attention_mask
            if attention_mask is None:
                return last_hidden_state[:, -1, :]
            # compute index of last token per sample
            lengths = attention_mask.sum(dim=1) - 1  # (batch,)
            batch_size = last_hidden_state.size(0)
            hidden_size = last_hidden_state.size(2)
            out = last_hidden_state[torch.arange(batch_size), lengths, :]  # (batch, hidden)
            return out
        elif self.pooling == 'mean':
            if attention_mask is None:
                return last_hidden_state.mean(dim=1)
            att = attention_mask.unsqueeze(-1)
            summed = (last_hidden_state * att).sum(1)
            lengths = att.sum(1).clamp(min=1e-6)
            return summed / lengths
        else:
            return last_hidden_state[:, 0, :]

    def forward(self, input_ids=None, attention_mask=None, labels=None, return_dict=True):
        # print(self.llm)
        # --- BEGIN QUICK-FIX: ensure inputs are on same device as model params ---
        # try:
        #     first_device = next(self.llm.parameters()).device
        # except StopIteration:
        #     first_device = None
        # print(first_device)
        # if first_device is not None:
        #     if input_ids is not None and input_ids.device != first_device:
        #         input_ids = input_ids.to(first_device)
        #     if attention_mask is not None and attention_mask.device != first_device:
        #         attention_mask = attention_mask.to(first_device)
        # --- END QUICK-FIX ---
        outputs = self.llm(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
                return_dict=True,
            )
        last_hidden = outputs.hidden_states[-1]
        # last_hidden_state: (batch, seq, hidden)
        # pprint(len(outputs.hidden_states))
        # for i, tensor in enumerate(outputs.hidden_states):
        #     pprint(f"Tensor {i}: {tensor.shape}")
        # print(last_hidden.shape)
        pooled = self.pool_hidden(last_hidden, attention_mask)  # (batch, hidden)
        pooled = self.dropout(pooled)

        if self.feat_shrink:
            pooled = pooled.to(self.feat_shrink_layer.weight.dtype)
            pooled = self.feat_shrink_layer(pooled)
        # pprint(self.classifier.weight.dtype)
        else:
            pooled = pooled.to(self.classifier.weight.dtype)
        logits = self.classifier(pooled)  # (batch, n_labels)

        loss = None

        if labels is not None:
            if labels.dtype != torch.float32:
                labels = labels.float()
            loss = self.loss_func(logits, labels)
        # print(logits.shape,labels.shape,loss)
        return TokenClassifierOutput(loss=loss, logits=logits)

class LlamaClaInfModel(PreTrainedModel):
    """
    Inference wrapper that writes emb/pred to provided memmap arrays.
    Mirror of BertClaInfModel but using LlamaClassifier style extraction.
    """
    def __init__(self, classifier_model, emb_memmap, pred_memmap, feat_shrink='', multi_label=True, pooling='last'):
        super().__init__(classifier_model.config)
        self.classifier_model = classifier_model
        self.emb = emb_memmap
        self.pred = pred_memmap
        self.feat_shrink = feat_shrink
        self.multi_label = multi_label
        self.pooling = pooling
        if multi_label:
            self.loss_func = nn.BCEWithLogitsLoss(reduction='mean')
        else:
            self.loss_func = nn.CrossEntropyLoss(label_smoothing=0.3, reduction='mean')

    @torch.no_grad()
    def forward(self, input_ids=None, attention_mask=None, labels=None, return_dict=True, node_id=None):
        # print(self.classifier_model)
        # --- BEGIN QUICK-FIX ---
        # try:
        #     first_device = next(self.classifier_model.base_model.parameters()).device
        # except StopIteration:
        #     first_device = None
        #
        # if first_device is not None:
        #     if input_ids is not None and input_ids.device != first_device:
        #         input_ids = input_ids.to(first_device)
        #     if attention_mask is not None and attention_mask.device != first_device:
        #         attention_mask = attention_mask.to(first_device)
        # --- END QUICK-FIX ---
        outputs = self.classifier_model.llm(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
                return_dict=True,
        )
        # outputs = self.classifier_model.base_model(
        #     input_ids=input_ids,
        #     attention_mask=attention_mask,
        #     # output_hidden_states=True,
        #     return_dict=True,
        # )
        last_hidden = outputs.hidden_states[-1]
        # pooling function same as above
        if self.pooling == 'first':
            cls_emb = last_hidden[:, 0, :]
        elif self.pooling == 'last':
            if attention_mask is None:
                cls_emb = last_hidden[:, -1, :]
            else:
                lengths = attention_mask.sum(dim=1) - 1
                cls_emb = last_hidden[torch.arange(last_hidden.size(0)), lengths, :]
        else:  # mean
            att = attention_mask.unsqueeze(-1)
            summed = (last_hidden * att).sum(1)
            lengths = att.sum(1).clamp(min=1e-6)
            cls_emb = summed / lengths

        if self.feat_shrink:
            cls_emb = self.classifier_model.feat_shrink_layer(cls_emb)

        logits = self.classifier_model.classifier(cls_emb)

        # save to memmap: node_id must be provided by dataset collator
        if node_id is not None:
            batch_nodes = node_id.cpu().numpy()
            # print(batch_nodes.shape, cls_emb.shape, logits.shape)
            self.emb[batch_nodes] = cls_emb.cpu().numpy().astype(np.float16)
            self.pred[batch_nodes] = logits.cpu().numpy().astype(np.float16)

        loss = None
        if labels is not None:
            if self.multi_label:
                loss = self.loss_func(logits, labels.float())
            else:
                if labels.shape[-1] == 1:
                    labels = labels.squeeze()
                loss = self.loss_func(logits, labels)

        return TokenClassifierOutput(loss=loss, logits=logits)