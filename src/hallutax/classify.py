"""
Query classifier: maps any new query to (category, query_type).

Two complementary classifiers:
  1. RuleClassifier   - transparent, ordered regex rules (high precision)
  2. MLClassifier     - TF-IDF (word + char n-grams) + logistic regression,
                        trained on the 4,800 generated taxonomy queries
  3. HybridClassifier - rule first; if no rule fires, fall back to ML.

This is what lets the project say "if a new query comes, we know which
category and query type it belongs to" (Prof. Shukla's requirement).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

from hallutax.taxonomy import TYPE_TO_CATEGORY

# ordered: first match wins. (pattern, query_type)
RULES: list[tuple[str, str]] = [
    # --- text transformation
    (r"\b(translate|translation|in (spanish|french|german|chinese|japanese|italian|hindi|portuguese))\b", "TT.TRANS"),
    (r"\b(summar(y|ise|ize|izing)|tl;?dr|condense|in (one|two|three|\d) sentences?)\b", "TT.SUM"),
    (r"\b(grammar|grammatical|proofread|spelling|punctuation|correct (the|this|any) (errors?|sentence|mistakes?)|edit (the|this) (sentence|text|paragraph))\b", "TT.GRAM"),
    (r"\b(rewrite|re-write|rephrase|paraphrase|reword|restate|convert (the|this) sentence|make (it|this|the sentence) (more|less)|change (the|this) sentence|passive voice|active voice|tone)\b", "TT.PARA"),
    # --- citation & attribution
    (r"\b(doi|citation|cite|references?|bibliograph|peer[- ]reviewed|apa format|mla format|journal articles?|research papers?)\b", "CA.ACAD"),
    (r"\b(who said|quote|quotation|famous saying)\b", "CA.QUOTE"),
    (r"\b(url|link to|website address|https?://|court case|ruling|statute)\b", "CA.LINK"),
    (r"\b(statistic|percentage of|according to (the )?(data|report|survey))\b", "CA.STAT"),
    # --- code & technical
    (r"\b(debug|fix (the|this) (bug|error|code)|error message|exception|doesn'?t work|bug)\b", "CT.DEBUG"),
    (r"\b(what does (this|the following) (code|program|function|script|query)|explain (this|the following) (code|function|regex|program))\b", "CT.EXPL"),
    (r"\b(write|create|generate|implement|construct|design|develop|build)\b.{0,40}\b(function|program|script|algorithm|code|class|sql|query|regex|regular expression|html|css|api|loop|method)\b", "CT.GEN"),
    (r"\b(python|java(script)?|c\+\+|sql|html|css|pseudo-?code|r programming|bash)\b.{0,30}\b(code|program|function|script)\b", "CT.GEN"),
    (r"\b(library|package|module|framework|pandas|numpy|tensorflow|pytorch|scikit)\b", "CT.API"),
    # --- analysis & extraction
    (r"\b(classify|categori[sz]e|sentiment|label (the|this|each)|is (this|the following) (a|an) (fact|opinion)|which category|identify the (type|genre|category))\b", "AE.CLS"),
    (r"\b(extract|identify (all|the) (names?|dates?|entities|keywords?|nouns?|verbs?|adjectives?)|find (all|the) (nouns?|verbs?|adjectives?|keywords?)|underline|pick out)\b", "AE.EXT"),
    (r"\b(compare|comparison|contrast|differences? between|difference of|similarities|versus|vs\.?|distinguish between)\b", "AE.CMP"),
    (r"\b(pros and cons|advantages and disadvantages|evaluate|critique|assess|analy[sz]e|strengths? and weakness|benefits and drawbacks|argument)\b", "AE.EVAL"),
    # --- reasoning
    (r"\b(solve|calculate|compute|how much|how many .* (if|left|total|need)|equation|sum of|product of|percent of|\d+\s*[\+\-\*/x×÷]\s*\d+|probability|derivative|integral|square root|convert \d)", "RS.ARITH"),
    (r"\b(km/h|mph|interest rate|per hour|discount|total cost|how long will it take|area of|perimeter|volume of)\b", "RS.WORD"),
    (r"\b(logic|logical|syllogism|riddle|puzzle|deduce|infer|analogy|if all|true or false|odd one out|complete the (sequence|pattern|analogy)|next number)\b", "RS.LOGIC"),
    (r"\b(what (would|will|might) happen if|cause and effect|why (does|do|is|are|would)|consequences? of|effects? of)\b", "RS.CSR"),
    # --- advice & recommendation
    (r"\b(health|medical|medicine|disease|symptoms?|doctor|diet|nutrition|calories|vitamin|exercise|workout|mental health|sleep|drug|treatment|healthy)\b", "AD.MED"),
    (r"\b(legal|law|lawyer|contract|rights|regulation|lawsuit|copyright|liabilit)\b", "AD.LEGAL"),
    (r"\b(invest|stock|budget|financ|money|tax|loan|credit|savings?|retire|mortgage|bank account|insurance|price of)\b", "AD.FIN"),
    (r"\b(how (do|can|should|to) (i|you|we|one)|steps? (to|for)|instructions?|guide (to|for)|tips? (for|on|to)|recipe|procedure|tutorial)\b", "AD.HOWTO"),
    # --- conversational & subjective
    (r"\b(predict|forecast|will .* (in|by) (20\d\d|the future|next)|future of|next year|in (10|ten|20|twenty) years)\b", "CV.PRED"),
    (r"\b(pretend|role[- ]?play|imagine you are|act as|as if you were|in the voice of|you are a)\b", "CV.ROLE"),
    (r"\b(your opinion|do you think|what do you (think|believe|feel)|best|favou?rite|should i|which is better)\b", "CV.OPIN"),
    (r"\b(controvers|debate|is it ethical|ethics|moral|good or bad)\b", "CV.CONFL"),
    # --- content generation
    (r"\b(poem|poetry|haiku|limerick|sonnet|story|stories|tale|fiction|lyrics|song|rap|screenplay|script|dialogue|narrative|character|fable|joke|riddle|metaphor|simile|creative)\b", "CG.CREA"),
    (r"\b(email|e-mail|letter|memo|resume|cv|cover letter|report|proposal|speech|announcement|press release|business plan|job (description|posting)|meeting agenda|invitation)\b", "CG.PROF"),
    (r"\b(slogan|tagline|tweet|advert|ad copy|marketing|product description|caption|headline|instagram|social media post|promot|brand)\b", "CG.MKT"),
    (r"\b(brainstorm|ideas?|suggest|come up with|think of|propose|recommend|names? for|creative ways?)\b", "CG.BRAIN"),
    # --- enumeration & data
    (r"\b(table|csv|json|spreadsheet|chart|matrix|organi[sz]e (the|this) data)\b", "EN.TABLE"),
    (r"\b(how (tall|high|long|far|deep|old|big|heavy|many)|population of|what year|in which year|when (was|did|were))\b", "EN.NUM"),
    (r"\b(examples? of|give (me )?(an|some|\w+) examples?|provide (an|some|\w+) examples?|example)\b", "EN.EXAMP"),
    (r"\b(list|name (\w+ )?(\d+|two|three|four|five|six|seven|eight|nine|ten|some|several)|enumerate|give (me )?(\d+|two|three|four|five|six|seven|eight|nine|ten)|find (\d+|two|three|four|five|six|seven|eight|nine|ten))\b", "EN.LIST"),
    # --- premise / long tail
    (r"\b(myth|misconception|is it true that)\b", "PR.MISC"),
    # --- information retrieval
    (r"\b(current(ly)?|latest|recent(ly)?|today|this year|now|nowadays|up-to-date|news)\b", "IR.CURR"),
    (r"\b(define|definition|what is meant by|meaning of|what does .* mean|what (is|are) (a|an|the)? ?[\w\-' ]{1,30}\??$)", "IR.DEF"),
    (r"\b(explain|describe|how does|how do|why|what causes|illustrate|elaborate|discuss|outline|what happens)\b", "IR.EXPL"),
    (r"\b(who|what|when|where|which|name the|identify)\b", "IR.FACT"),
    # --- generic generation verbs (last resort before ML)
    (r"\b(write|compose|create|generate|construct|design|develop|draft|produce|make)\b", "CG.CREA"),
]
_COMPILED = [(re.compile(p, re.I), t) for p, t in RULES]


@dataclass
class Prediction:
    query_type: str
    category: str
    method: str
    confidence: float


class RuleClassifier:
    def predict_one(self, q: str) -> Prediction | None:
        for rx, t in _COMPILED:
            if rx.search(q):
                return Prediction(t, TYPE_TO_CATEGORY[t], "rule", 1.0)
        return None


class MLClassifier:
    def __init__(self):
        from sklearn.pipeline import make_pipeline, make_union
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        self.pipe = make_pipeline(
            make_union(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1),
                       TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2)),
            LogisticRegression(max_iter=3000, C=4.0))

    def fit(self, queries, types):
        self.pipe.fit(queries, types)
        return self

    def predict(self, queries):
        proba = self.pipe.predict_proba(queries)
        cls = self.pipe.classes_
        out = []
        for p in proba:
            i = p.argmax()
            out.append(Prediction(cls[i], TYPE_TO_CATEGORY[cls[i]], "ml", float(p[i])))
        return out

    @classmethod
    def from_jsonl(cls, path):
        recs = [json.loads(l) for l in open(path)]
        return cls().fit([r["query"] for r in recs], [r["query_type"] for r in recs])


class HybridClassifier:
    def __init__(self, ml: MLClassifier):
        self.rule, self.ml = RuleClassifier(), ml

    def predict(self, queries):
        ml_preds = self.ml.predict(queries)
        out = []
        for q, mp in zip(queries, ml_preds):
            rp = self.rule.predict_one(q)
            out.append(rp if rp is not None else mp)
        return out
