# ICAPS-27 admin checklist (due Dec 7, 2026, 11:59 PM UTC-12)

A person on the team must do each of these. Everything below is a draft. Facts come from the ICAPS-27 pages as read on Dec 1, 2026; check the live pages before submitting anything.

- CFP: https://icaps27.icaps-conference.org/calls/cfp/
- PC self-nomination: https://icaps27.icaps-conference.org/calls/pc_nominations/
- Submission system (EasyChair): https://easychair.org/conferences/?conf=icaps27

## 0. First, ask the CS238 staff (do this today)

We should get an answer before registering the abstract, since the course may have rules about submitting class projects. Draft email:

> **Subject:** CS238 final project — OK to submit to ICAPS 2027?
>
> Hi CS238 teaching team,
>
> Our team (Juli Huang, Jolie Li, Summer Li) is working on the final project "To Check or Not to Check? Commitment-Aware Task Verification for Hospital Delivery Robots." We are thinking about submitting a 4-page version to the ICAPS 2027 main track (abstract due Dec 7, paper due Dec 14, double-blind review).
>
> Could you tell us:
> 1. Is it OK to submit the project to an external conference while the course is running, and to reuse the same code and results in both the course report and the submission?
> 2. Does anything about the course report need to change? For example, does it need to mention the submission, or are there restrictions on sharing the report publicly during anonymous review?
> 3. Is there anything else we should check before submitting, such as a course policy on external publication or acknowledgments?
>
> Thank you!
> Jolie (for the team)

- [ ] Sent by: ________ on ________
- [ ] Answer received, and it allows submission

## 1. PC/SPC self-nomination (one author)

The CFP says each submission needs at least one author who serves on the ICAPS-27 PC or SPC, *unless no author meets the minimum qualifications*. An author qualifies if they have:

1. published at least one paper at a peer-reviewed conference in planning and scheduling or a related area (for example ICAPS, AAAI, IJCAI, SoCS, ECAI, NeurIPS, ICML, ICLR, AAMAS, RSS, ICRA, or IROS), **and**
2. reviewed before, including as a sub-reviewer.

If someone qualifies, at least one qualifying author must accept a PC invitation or self-nominate by Dec 7. The nominations page gives the date only, with no time or timezone, so treat it as the morning of Dec 7.

- [ ] Each author checks honestly whether they meet both criteria: Juli ☐ yes ☐ no, Jolie ☐ yes ☐ no, Summer ☐ yes ☐ no
- [ ] If at least one does: that person fills in the form linked from the nominations page (https://docs.google.com/forms/d/e/1FAIpQLSfU8l1oxIqDgl2cUEIKc2DpUdXZs3BgiUSAaqp3w1uiXJSz2w/viewform) by Dec 7
- [ ] If nobody does: write down why (for example, no prior peer-reviewed publications) in case the chairs ask. Do not self-nominate without meeting the criteria.
- [ ] Done by: ________

## 2. Abstract registration on EasyChair

- [ ] One author creates an EasyChair account and registers the paper at https://easychair.org/conferences/?conf=icaps27 before Dec 7, 11:59 PM UTC-12
- [ ] Track: **main track** (the work is framed as planning under uncertainty and compared with POMDP methods). The other track, "Planning Under a Different Name", is for work framed mainly in another community's terms.
- [ ] Add all three authors in EasyChair. The paper itself must stay anonymous.
- [ ] Title: *To Check or Not to Check? Commitment-Aware Task Verification for Hospital Delivery Robots*
- [ ] Abstract (141 words; it uses the pre-integration numbers, so update them if the Dec 12 results change):

> Hospital delivery robots carry requests that can be redirected or cancelled while the robot is travelling. Checking a request costs time, and the reply arrives after a delay and describes the request as it was when the query was sent. We study when such a robot should check, focusing on route segments where turning back is expensive. We model the task as a POMDP with a hidden request status, delayed timestamped reports, and a reversal cost. We compare simple query rules, a commitment-aware query rule, and an exact finite-horizon belief-state planner on 500 paired episodes in each of nine settings. Adding the commitment term to an information-age rule raises mean reward by 7.5 to 20.2 points in the three settings where reversals are costly and reply delays short, and changes nothing elsewhere. The exact planner beats every heuristic in every setting.

- [ ] Keywords (suggested): planning under uncertainty; POMDP; value of information; execution monitoring; delayed observations; service robots
- [ ] Registered by: ________

## 3. Check the official CFP for changes

As read on Dec 1, 2026. Tick each item after rechecking the live page.

- [ ] Abstract deadline Dec 7, 2026, 11:59 PM UTC-12; paper deadline Dec 14, 2026, 11:59 PM UTC-12
- [ ] Short paper: 4 pages plus extra page(s) for references, formatted with the AAAI-27 Author Kit (https://aaai.org/authorkit27/)
- [ ] Double-blind: no names or affiliations; cite our own prior work in the third person
- [ ] arXiv: the CFP asks authors not to post to arXiv from two weeks before the deadline until notification. **That window is already open, so do not post a preprint.**
- [ ] No concurrent submission: the paper may not be under review elsewhere, or accepted or published, during ICAPS review
- [ ] Supplementary material: optional, anonymized, due with the paper, at most 100 MB total. Reviewers need not read it, so the paper must stand alone. Anonymized links are allowed if they do not change after submission.
- [ ] Code: authors are encouraged to release code and include an availability statement (persistent archive with a DOI for camera-ready). The AAAI reproducibility checklist is not required.
- [ ] Author response Feb 4–8, 2027; notification Feb 26, 2027; conference June 27 – July 2, 2027, Columbia, SC, USA

Things the CFP did not say clearly (ask the chairs if they matter):

- Whether course reports, workshops or tech reports count as prior publication.
- A time or timezone for the self-nomination deadline.
- Whether specific anonymous-repository services are allowed. The CFP only says "anonymized external links".
