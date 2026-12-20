# أسئلة وأجوبة لمناقشة الدكتور: GraphDispatch (Graph RL for Job-Shop Scheduling)

> هذا الملف للتحضير للمناقشة الشفوية. كل الأرقام من [`results/tables.md`](results/tables.md) و[`report/DEFENSE_NOTES.md`](report/DEFENSE_NOTES.md) و[README.md](README.md).
> المصطلحات العلمية مكتوبة بالإنجليزية كما هي، ومعها تعريفها بالإنجليزية وشرحها بالعربية.
> علامة **(مُختبَر)** تعني نتيجة قسناها في المشروع. علامة **(تحليل)** تعني استنتاجًا لم نختبره، فقُلها للدكتور بهذا الوضوح.
> الـ gap دائمًا بالـ %: كلما كان أصغر كان أفضل. pp = percentage points (فرق بين نسبتين).

## المحتويات

1. [المشروع في 30 ثانية](#1-المشروع-في-30-ثانية)
2. [قاموس المصطلحات (Glossary)](#2-قاموس-المصطلحات-glossary)
3. [المشكلة والـ MDP](#3-المشكلة-والـ-mdp)
4. [الـ models والتقنيات: كيف تعمل؟ لماذا؟ أفضل وأسوأ حالة](#4-الـ-models-والتقنيات-كيف-تعمل-لماذا-أفضل-وأسوأ-حالة)
5. [المقارنة: الأفضل، الأسوأ، وأفضل trade-off](#5-المقارنة-الأفضل-الأسوأ-وأفضل-trade-off)
6. [الـ extension: job-heavy fine-tuning](#6-الـ-extension-job-heavy-fine-tuning)
7. [أسئلة "ماذا لو؟" (What if)](#7-أسئلة-ماذا-لو-what-if)
8. [أسئلة صعبة متوقعة من الدكتور](#8-أسئلة-صعبة-متوقعة-من-الدكتور)
9. [أرقام يجب حفظها](#9-أرقام-يجب-حفظها)
10. [القيود والعمل المستقبلي](#10-القيود-والعمل-المستقبلي)

---

## 1. المشروع في 30 ثانية

المشكلة هي الـ Job-Shop Scheduling Problem (JSSP): عندنا n jobs، وكل job فيه m operations يجب أن تمر على m machines بترتيب محدد. الهدف: أقل makespan (وقت انتهاء آخر operation).
الحالة هي disjunctive graph للجدول الجزئي. في كل خطوة نختار **job**، وتوضع الـ operation التالية منه في أول وقت ممكن على الـ machine.
شبكة GNN صغيرة (22 274 parameter) من نوع relation-typed تعطي score لكل job مرشح.

التدريب على مرحلتين، وكله على CPU لابتوب (Apple M3):
1. **Imitation (Behaviour Cloning):** الشبكة تقلّد جداول مثلى من CP-SAT على 400 instance بحجم 10x10.
2. **PPO fine-tuning:** مع group-relative advantage بدون critic (فكرة POMO / GRPO).

قارنّا مع 6 dispatching rules، وCP-SAT، وشبكة بدون message passing (MLP)، وGNN بالـ imitation فقط، وثلاثة ablations. 5 seeds، وpaired bootstrap CIs، واختبرنا أحجامًا أكبر وbenchmarks عامة (Taillard وOR-Library) ومدد غير دقيقة وتعطّل machines.

**الرسالة الأساسية:**
- طريقتنا أفضل من أفضل rule بـ 5.34 pp على 10x10.
- **نتيجة سلبية صادقة:** على حجم التدريب، الشبكة بدون message passing أفضل بالـ greedy decoding.
- **لكن الـ graph يفيد عند التعميم:** الـ GNN أفضل من الـ MLP في 10 من 11 مجموعة أكبر.
- الـ extension (fine-tuning على instances فيها jobs أكثر من machines) جعل الـ policy أفضل من أفضل rule في كل الـ 11 مجموعة الأكبر.

---

## 2. قاموس المصطلحات (Glossary)

### المشكلة

| Term | English definition | الشرح بالعربية |
|---|---|---|
| Job-Shop Scheduling Problem (JSSP) | Schedule n jobs on m machines; each job is a fixed sequence of operations, each on a given machine with a given duration. | جدولة n مهمة على m آلة. كل مهمة لها ترتيب ثابت من العمليات. |
| Job | An ordered list of operations that must run one after another. | مهمة: قائمة عمليات بترتيب ثابت. |
| Operation | One processing step of a job on one machine for a fixed duration. | عملية: خطوة واحدة على آلة واحدة لمدة معينة. |
| Machine | A resource that can process only one operation at a time. | آلة: تعالج عملية واحدة فقط في نفس الوقت. |
| Precedence constraint | An operation cannot start before the previous operation of its job ends. | قيد الترتيب داخل المهمة. |
| Capacity constraint | Two operations on the same machine cannot overlap. | قيد سعة الآلة: لا تداخل. |
| Makespan (C_max) | The completion time of the last operation in the schedule. | وقت انتهاء آخر عملية. هذا ما نريد تقليله. |
| Optimality gap | (C_max − reference) / reference × 100, where the reference is the optimum or best-known bound. | نسبة البُعد عن الحل الأمثل. 0% = أمثل. |
| NP-hard | No known algorithm solves every instance in polynomial time. | لا توجد طريقة سريعة معروفة لحل كل الحالات بدقة. لذلك نستخدم heuristics. |
| Instance size n x m | n jobs and m machines (e.g. 10x10). | حجم المسألة: عدد المهام × عدد الآلات. |
| Job-heavy instance | An instance with many more jobs than machines (e.g. 50x15). | مسألة فيها مهام أكثر بكثير من الآلات. |

### الـ graph والـ GNN

| Term | English definition | الشرح بالعربية |
|---|---|---|
| Disjunctive graph | Nodes are operations; conjunctive (job) arcs encode precedence; disjunctive (machine) arcs encode the order on each machine. | تمثيل المسألة كـ graph: العقد = العمليات، والأسهم = الترتيب. |
| Job arcs (conjunctive) | Fixed directed edges between consecutive operations of a job. | أسهم ثابتة بين عمليات نفس المهمة. |
| Machine arcs (disjunctive) | Edges between operations on the same machine, in start-time order; added as the schedule is built. | أسهم بين العمليات المجدولة على نفس الآلة. تُضاف أثناء البناء، فالـ graph يتغيّر. |
| Graph Neural Network (GNN) | A neural network that computes node embeddings by repeatedly exchanging messages between neighbouring nodes. | شبكة تتعلم تمثيلًا لكل عقدة من جيرانها. |
| Message passing | Each node aggregates information (messages) from its neighbours and updates its embedding. | كل عقدة تجمع معلومات من جيرانها وتحدّث تمثيلها. |
| Node embedding (h) | A learned vector that represents a node. | متجه يمثل العقدة. عندنا طوله 32. |
| Relation-typed (R-GCN style) | Different edge types (job-pred, job-succ, machine-pred, machine-succ) get different weights. | كل نوع سهم له أوزان مختلفة. |
| GIN | Graph Isomorphism Network: update = MLP of the node plus its aggregated neighbours. | نوع من طبقات الـ GNN قوي في التمييز بين الـ graphs. |
| Residual connection | Adding the layer input to its output: h' = h + f(h). | إضافة المدخل إلى المخرج، فيصبح التدريب أسهل. |
| LayerNorm | Normalises each vector to zero mean and unit variance, with learned scale and shift. | تطبيع كل متجه، فيصبح التدريب مستقرًا. |
| Mean pooling | The average of all node embeddings, used as a graph embedding. | متوسط كل العقد = تمثيل للـ graph كله. |
| MLP | Multi-Layer Perceptron: a plain feed-forward network. | شبكة عادية بدون graph. الـ baseline عندنا = نفس الشبكة مع حذف كل الأسهم. |
| Inductive / size-agnostic | The same weights run on graphs of any size. | نفس الأوزان تعمل على أي حجم مسألة. |

### الـ RL والتعلّم

| Term | English definition | الشرح بالعربية |
|---|---|---|
| Markov Decision Process (MDP) | States, actions, transitions, rewards and a discount. | الإطار الرياضي للقرار المتتالي. |
| Policy π(a\|s) | A probability distribution over actions given the state. | احتمال اختيار كل job في الحالة الحالية. |
| Action masking | Setting the probability of invalid actions to zero (logit −1e9). | منع الأفعال غير الممكنة (مثل job انتهى). |
| Masked softmax | A softmax over only the valid actions. | softmax على الأفعال الممكنة فقط. |
| Behaviour Cloning (BC) / Imitation learning | Supervised learning of the expert's action in each state. | تعلم مُراقَب: الشبكة تقلّد قرار الخبير في كل حالة. |
| Expert | The source of correct actions; here, optimal CP-SAT schedules. | الخبير: جداول CP-SAT المثلى. |
| Covariate shift | The learned policy visits states the expert never visited, where its errors grow. | الـ policy تصل إلى حالات لم يرها الخبير، فتتراكم الأخطاء. |
| DAgger | Dataset Aggregation: label the states the learner visits with the expert's action, and retrain. | علاج الـ covariate shift: نسأل الخبير عن الحالات التي تزورها الـ policy. |
| PPO | Proximal Policy Optimization: policy-gradient RL with a clipped objective that limits the size of each update. | خوارزمية RL تمنع التحديث الكبير المفاجئ للـ policy. |
| Clipped surrogate objective | min(ρ·A, clip(ρ, 1−ε, 1+ε)·A), with ρ = π_new / π_old. We use ε = 0.2. | دالة الهدف في PPO: تقصّ نسبة الاحتمالات حتى لا تبتعد الـ policy كثيرًا. |
| Advantage (A) | How much better an action was than the expected baseline. | كم كان الفعل أفضل من المتوقع. |
| Actor-Critic | An actor (policy) plus a critic (value network) that estimates the baseline. | الـ actor يختار، والـ critic يقدّر القيمة. |
| GAE(λ) | Generalized Advantage Estimation: an exponentially weighted mix of multi-step TD advantages. | طريقة لحساب الـ advantage من الـ critic. استخدمناها في الـ ablation (λ = 0.95). |
| Group-relative advantage | Sample K solutions of the same instance; A_k = (mean group makespan − C_k) / Z. No critic is needed (POMO, GRPO). | نحل نفس المسألة 8 مرات ونقارن كل حل بمتوسط المجموعة. |
| Entropy bonus | An extra term that rewards a spread-out policy, to keep exploring. We use 0.01. | مكافأة صغيرة على التنوع حتى تستمر الـ policy في الاستكشاف. |
| Greedy decoding | Always pick the action with the highest probability. | نختار دائمًا الأعلى احتمالًا. حل واحد. |
| Sampling (best-of-K) | Sample K solutions from the policy and keep the best one. | نأخذ 32 حلًا عشوائيًا ونحتفظ بالأفضل. |
| Telescoping reward | Per-step rewards whose sum collapses to (first term − last term). | مكافآت مجموعها يختصر إلى الفرق بين البداية والنهاية. |
| Fine-tuning | Continuing training from a trained checkpoint, often on new data. | متابعة التدريب من نموذج مدرَّب. |
| Warm start | Initialising RL from a pretrained (here, BC) policy. | بداية PPO من نموذج الـ imitation بدل أوزان عشوائية. |
| Gradient accumulation | Summing gradients over several chunks before one optimizer step, to fit memory. | جمع الـ gradients على أجزاء ثم خطوة واحدة، لتوفير الذاكرة. |

### الـ baselines والتقييم

| Term | English definition | الشرح بالعربية |
|---|---|---|
| Priority Dispatching Rule (PDR) | A hand-made rule that scores the candidate jobs and dispatches the best one. | قاعدة يدوية بسيطة تختار الـ job التالي. |
| SPT | Shortest Processing Time: choose the job whose next operation is shortest. | أقصر عملية أولًا. |
| MWKR | Most Work Remaining: choose the job with the most remaining processing time. | المهمة التي بقي لها أكبر عمل. |
| MOR | Most Operations Remaining. | المهمة التي بقي لها أكثر عدد عمليات. |
| FIFO | First In First Out: the job whose next operation became ready earliest. | من جاء أولًا يُخدم أولًا. |
| FDD/MWKR | Flow Due Date divided by Most Work Remaining (Sels et al., 2012). | نسبة بين وقت الانتهاء المتوقع والعمل المتبقي. أفضل rule على 10x10. |
| CP-SAT | Google OR-Tools solver that combines constraint programming, SAT and LP techniques; it can prove optimality. | solver دقيق يجد الحل الأمثل ويثبته، لكن وقته يكبر أسيًا. |
| Lower bound (LB) | A value that the makespan can never be below. | حد أدنى لا يمكن أن يكون الـ makespan أقل منه. |
| Trivial lower bound (Z) | The larger of the longest job and the busiest machine total. | أكبر قيمة بين: أطول مهمة، وأكثر آلة عملًا. نستخدمه لتطبيع الـ features والـ reward. |
| Taillard benchmark | 80 standard instances ta01–ta80, from 15x15 to 100x20 (Taillard, 1993). | مجموعة مسائل قياسية مشهورة. |
| OR-Library classics | Classic instances (ft, la, abz, orb, swv, yn) distributed through OR-Library. | مسائل كلاسيكية قديمة للمقارنة. |
| Ablation | Removing or changing one component to measure its effect. | حذف جزء واحد لنعرف قيمته. |
| Control experiment | The same extra budget without the factor under test, to separate its effect. | تجربة ضابطة: نفس التدريب الإضافي بدون العامل المختبَر. |
| Paired bootstrap CI | A confidence interval of the mean difference on the same instances, by resampling them. | فترة ثقة للفرق بين طريقتين على نفس المسائل. إذا لم تحتوِ الصفر فالفرق significant. |
| Out-of-distribution (OOD) generalization | Performance on data unlike the training data (other sizes, benchmarks). | الأداء على مسائل مختلفة عن التدريب. |
| Right-shift repair | When real durations differ from the plan, keep the order and push operations later as needed. | تنفيذ الخطة بنفس الترتيب مع تأخير العمليات عند الحاجة. |
| Machine downtime | Time windows in which a machine cannot work. | فترات تعطّل الآلة. |
| MPS | Metal Performance Shaders: PyTorch's backend for the Apple GPU. | الـ GPU في أجهزة Apple. |

---

## 3. المشكلة والـ MDP

### س: كيف عرّفت الـ MDP؟

**ج:**

| العنصر | التعريف |
|---|---|
| State | الـ disjunctive graph للجدول الجزئي، مع 7 features لكل عقدة |
| Action | اختيار **job**. العملية التالية منه توضع في أول وقت ممكن على آلتها (left-shift insertion في الفراغات). الـ jobs المنتهية masked |
| Reward | `r_t = (LB_t − LB_{t+1}) / Z` |
| Discount | γ = 1 |
| Episode | n·m خطوة بالضبط؛ تنتهي عندما تُجدول كل العمليات |
| Environment | simulator دقيق لـ static JSSP. التعطّل وضوضاء المدد فقط في اختبارات الـ robustness |

### س: ما الـ 7 node features؟

**ج:** لكل عملية:
1. هل جُدولت (scheduled flag).
2. الحد الأدنى لوقت الانتهاء / Z.
3. المدة / أكبر مدة.
4. العمل المتبقي في الـ job / Z.
5. الحمل غير المجدول على الآلة / Z.
6. هل هي مرشحة الآن (candidate flag).
7. وقت جاهزية الآلة / Z.

القسمة على Z تجعل كل الـ features مستقلة عن حجم المسألة، فتعمل نفس الشبكة على 10x10 و100x20.

### س: لماذا هذا الـ reward؟ ولماذا γ = 1؟

**ج:** مجموع المكافآت يختصر (telescopes): `Σ r_t = (LB_0 − C_max) / Z`. أي أن الـ return = −makespan مطبَّع + ثابت. تعظيم الـ return = تقليل الـ makespan بالضبط.
γ = 1 لأن طول الـ episode ثابت (n·m خطوة). الخصم سيجعل الـ policy تفضّل الخطوات الرخيصة في البداية بدون فائدة.
والقسمة على Z تجعل حجم الـ reward متقاربًا لكل أحجام المسائل.

### س: كيف تضمن أن الجدول صالح (feasible)؟

**ج:** بالتصميم (by construction):
- الفعل هو job، وليس عملية أو وقت بداية. العملية التالية في الـ job هي الوحيدة المسموحة (precedence).
- توضع في أول فراغ على آلتها يكفي لها (capacity).
- الـ jobs المنتهية masked.
- الدالة `schedule.verify` تتحقق من الترتيب والتداخل والتعطّل، والـ tests تشغّلها على كل rule وpolicy.

لذلك الـ feasibility = 100% بدون penalty terms.

### س: لماذا الفعل هو job وليس عملية؟

**ج:** لأن كل job له عملية واحدة فقط مسموحة في أي وقت. اختيار job = اختيار العملية التالية الوحيدة الممكنة منه.
هذا يجعل الـ action space صغيرًا (n على الأكثر) وكل فعل صالح دائمًا. هذا نفس تصميم L2D (Zhang et al., 2020).

---

## 4. الـ models والتقنيات: كيف تعمل؟ لماذا؟ أفضل وأسوأ حالة

### 4.1 الـ GNN encoder (قلب الطريقة)

- **كيف يعمل:** 3 طبقات، hidden = 32، relation-typed GIN-style. في كل طبقة كل عملية تأخذ رسائل من 4 جيران: job-pred، job-succ، machine-pred، machine-succ:
  `h_i' = LayerNorm( h_i + MLP([h_i ‖ m_job-pred ‖ m_job-succ ‖ m_mach-pred ‖ m_mach-succ]) )`
- **لماذا O(N):** كل عملية لها على الأكثر جار واحد من كل نوع. رسائل الـ job مجرد إزاحة tensor (لأن العقد مرتبة job-major)، ورسائل الـ machine عملية gather واحدة. لا sparse operations ولا مصفوفة N×N.
- **الـ actor:** score لكل job مرشح = `MLP([h_op ‖ mean-pool(h)])`، ثم masked softmax.
- **لماذا GNN:** نفس الأوزان تعمل على أي حجم، والـ graph يُظهر بنية المسألة (الترتيب داخل الـ job وعلى الآلة).
- **أفضل حالة (مُختبَر):** التعميم على أحجام أكبر. أفضل من الـ MLP في 10 من 11 مجموعة أكبر (مثلًا 20x20: 8.49 مقابل 11.44؛ ta 30x20: 27.57 مقابل 34.86).
- **أسوأ حالة (مُختبَر):** على 10x10 بالـ greedy decoding أسوأ من الـ MLP (12.51 مقابل 10.96، فرق 1.55 pp، CI [1.01, 2.07]). وأبطأ في الـ inference (129 مقابل 68 ms).

### 4.2 Behaviour Cloning (GNN-BC، imitation only)

- **كيف يعمل:** 400 instance عشوائية 10x10 تُحل بالأمثل بـ CP-SAT. نعيد تشغيل عمليات كل جدول أمثل بترتيب وقت البداية، فنحصل على 40 000 حالة مع الفعل الصحيح (والإعادة تعطي نفس الحل الأمثل؛ عندنا test لهذا). ثم cross-entropy عادي: 8 epochs، batch 256، lr = 0.001.
- **لماذا:** PPO من الصفر بميزانية 40 iteration ضعيف جدًا. الـ imitation يعطي نقطة بداية جيدة في دقائق.
- **أفضل حالة (مُختبَر):** وحده أفضل من أفضل rule (13.98 مقابل 17.85 على 10x10). ودقة تقليد الـ GNN 49.4% مقابل 41.3% للـ MLP.
- **أسوأ حالة (مُختبَر):** أسوأ من بعد الـ PPO بـ 1.47 pp (CI [−2.09, −0.84]). ويعاني من الـ covariate shift: يتعلم فقط حالات الخبير، وعندما يخطئ يصل إلى حالات لم يرها.

### 4.3 PPO مع group-relative advantage (GNN-BC+PPO، الطريقة المقترحة)

- **كيف يعمل:** في كل iteration: 4 instances عشوائية × 8 جداول sampled لكل واحدة = 32 environment.
  الـ advantage: `A_k = (متوسط makespan المجموعة − C_k) / Z`. ثم PPO clipped (clip = 0.2)، epochs = 2، minibatches = 4، lr = 3e-4 ينزل إلى 10%، entropy = 0.01، max grad norm = 0.5، 40 iteration. نختار الـ checkpoint على الـ validation فقط.
- **لماذا group advantage وليس critic:** معظم الـ variance في الـ return يأتي من صعوبة الـ instance، وليس من قرارات الـ policy. طرح متوسط 8 حلول لنفس المسألة يلغي هذا بالضبط، فلا نحتاج value network.
- **أفضل حالة (مُختبَر):** 12.51 ± 0.53 على 10x10 (أفضل من أفضل rule بـ 5.34 pp). مع best-of-32 sampling يصبح 7.44 ± 0.23، وهذا أفضل نتيجة متعلّمة. وأفضل من critic+GAE بـ 1.38 pp.
- **أسوأ حالة (مُختبَر):** قبل الـ extension، الـ rules أفضل على ta 50x15 و50x20 و100x20 (بـ 4.1 و4.9 و7.4 pp). والـ MLP أفضل بالـ greedy على 10x10.

### 4.4 MLP-BC+PPO (RL بدون GNN)

- **كيف يعمل:** **نفس الشبكة بالضبط** ونفس عدد الـ parameters، لكن كل الرسائل أصفار (حذفنا كل الأسهم). كل عملية ترى features نفسها فقط + mean-pool.
- **لماذا:** المشروع يطلب RL baseline بدون GNN. نفس عدد الـ parameters يجعل المقارنة عادلة: الفرق الوحيد هو الـ message passing.
- **أفضل حالة (مُختبَر):** الأفضل على 10x10 بالـ greedy (10.96). والأسرع بين الـ models المتعلّمة (68 ms). وأفضل قليلًا مع التعطّل غير المرئي (10.92 مقابل 12.12).
- **أسوأ حالة (مُختبَر):** يسقط في التعميم: 20x20 11.44 (GNN 8.49)، ta 30x15 34.82 (GNN 27.50). ومع best-of-32 أسوأ من الـ GNN (8.78 مقابل 7.44) وفيه تشتت كبير (± 1.70).

### 4.5 الـ ablations

| Ablation | ماذا غيّرنا | 10x10 | النتيجة |
|---|---|---|---|
| بدون machine arcs (job-only) | حذف الأسهم بين العمليات على نفس الآلة | 11.70 | أفضل قليلًا على 10x10، لكن أسوأ عند التعميم (20x20: 10.55 مقابل 8.49؛ ta 30x20: 31.50 مقابل 27.57) |
| critic + GAE | value network + GAE(λ = 0.95) بدل الـ group baseline | 13.89 | أسوأ بـ 1.38 pp. في 2 من 5 seeds لم يتحسن عن الـ warm start أبدًا |
| PPO من الصفر | بدون imitation، نفس ميزانية PPO | 20.36 | أسوأ بـ 7.85 pp. الـ warm start ضروري بهذه الميزانية |

**لماذا critic+GAE أسوأ؟** الـ critic يبدأ غير مدرَّب بعد الـ imitation، فالـ advantage فيه ضوضاء كبيرة خلال 40 iteration. الـ group baseline لا يحتاج شبكة إضافية ومفيد من أول iteration.

### 4.6 الـ dispatching rules

- **كيف تعمل:** كل rule تعطي score لكل job، ونختار الأقل. تعمل **في نفس الـ environment** (نفس left-shift insertion)، فالفرق الوحيد هو أي job نختار.
- **لماذا:** هي ما يستخدمه المصنع فعلًا: سريعة جدًا وبسيطة ومفهومة.
- **أفضل حالة (مُختبَر):** الأسرع (10 إلى 16 ms لكل 10x10). وعلى المسائل job-heavy قوية جدًا: FIFO 20.68 على ta 50x15، وMOR 12.62 على ta 100x20.
- **أسوأ حالة (مُختبَر):** SPT سيئة جدًا (50.77 على 10x10)، **أسوأ من الاختيار العشوائي (37.45)**، لأنها تؤخر العمليات الطويلة حتى النهاية فيطول الـ makespan. وأفضل rule (FDD/MWKR) أسوأ من طريقتنا بـ 5.34 pp.

### 4.7 CP-SAT (الحل الدقيق)

- **كيف يعمل:** solver من Google OR-Tools يجمع constraint programming وSAT وLP، ويستطيع أن يثبت أن الحل أمثل.
- **لماذا:** مرجع دقيق للـ gap، وخبير للـ imitation.
- **أفضل حالة (مُختبَر):** أمثل مثبت على كل مسائل 10x10 (1.16 ثانية لكل مسألة). ومع ±30% خطأ في المدد تبقى خطته الأفضل (6.71%).
- **أسوأ حالة:** الوقت يكبر أسيًا مع الحجم (NP-hard)، فلا يصلح للمسائل الكبيرة أو للقرار الفوري. وخطته هي الأكثر تأثرًا بخطأ المدد (+6.71 pp، مقابل +3.55 لطريقتنا و+2.08 لـ FDD/MWKR).

---

## 5. المقارنة: الأفضل، الأسوأ، وأفضل trade-off

### الجدول الرئيسي (gap %، 5 seeds، greedy إلا إذا ذُكر غير ذلك)

| Method | 10x10 | 20x20 | ta 30x20 | OR-Lib | ms لكل 10x10 |
|---|---|---|---|---|---|
| GNN-BC+PPO (المقترح) | 12.51 | **8.49** | 27.57 | **17.96** | 129 |
| GNN-BC+PPO، best of 32 | **7.44** | – | – | – | 4 177 |
| MLP-BC+PPO | 10.96 | 11.44 | 34.86 | 20.06 | 68 |
| GNN-BC (imitation فقط) | 13.98 | 9.51 | **27.55** | 19.33 | 146 |
| GNN-PPO من الصفر | 20.36 | 15.92 | 34.54 | 25.59 | 138 |
| FDD/MWKR (أفضل rule) | 17.85 | 12.85 | 31.01 | 23.42 | 16 |
| SPT | 50.77 | 48.58 | 66.40 | 47.59 | 12 |
| Random | 37.45 | 32.08 | 48.52 | 36.71 | 12 |
| CP-SAT | 0 (أمثل مثبت) | – | – | – | 1 160 |

### س: ما أفضل model؟

**ج:**
- **الجودة المطلقة:** CP-SAT (أمثل)، لكنه لا يكبر.
- **أفضل نتيجة متعلّمة:** GNN-BC+PPO مع best-of-32 (7.44% على 10x10).
- **أفضل greedy على حجم التدريب:** MLP-BC+PPO (10.96%)، وهذه نتيجتنا السلبية.
- **أفضل تعميم:** GNN-BC+PPO (أفضل من الـ MLP في 10 من 11 مجموعة أكبر، ومن أفضل rule في 8 من 11).
- **بعد الـ extension:** GNN-BC+PPO + job-heavy fine-tune أفضل من أفضل rule في كل الـ 11 مجموعة الأكبر.

### س: ما أسوأ model؟

**ج:** SPT (50.77% على 10x10)، أسوأ حتى من Random (37.45%). وبين الـ models المتعلّمة: GNN-PPO من الصفر (20.36%)، أسوأ من أفضل rule.

### س: ما أفضل trade-off؟

**ج:** GNN-BC+PPO بالـ greedy decoding:
- جودة: 12.51% (أفضل من كل الـ rules على 10x10 بفرق كبير).
- سرعة: 129 ms، أي constructive heuristic خطي في عدد الخطوات (CP-SAT أسي).
- تعميم: يعمل على أي حجم بنفس الأوزان، ويفوز على الـ MLP في 10 من 11 مجموعة أكبر.
- تدريب رخيص: حوالي 15 دقيقة BC + 25 دقيقة PPO على CPU لابتوب.

وإذا كان عندنا وقت إضافي: best-of-32 (4 ثوانٍ بدل 129 ms) ينزل الـ gap إلى 7.44%.

| الموقف | الاختيار | السبب |
|---|---|---|
| قرار فوري جدًا وبسيط | FDD/MWKR | 16 ms، مفهوم، بلا تدريب |
| قرار سريع وجيد على أحجام مختلفة | GNN-BC+PPO greedy | أفضل توازن بين الجودة والسرعة والتعميم |
| عندنا ثوانٍ قليلة | GNN-BC+PPO best-of-32 | 7.44% |
| عندنا وقت والمسألة صغيرة | CP-SAT | أمثل مثبت |
| مسائل job-heavy | GNN + job-heavy fine-tune | يتفوق على الـ rules هناك |
| المدد غير دقيقة جدًا | FDD/MWKR يتأثر أقل (+2.08 pp) | لكن طريقتنا تبقى أفضل منه في القيمة المطلقة |

---

## 6. الـ extension: job-heavy fine-tuning

### س: لماذا عملت هذا الـ extension؟

**ج:** الـ policy المدرَّبة على 10x10 خسرت أمام الـ rules فقط في ta 50x15 و50x20 و100x20، وهي مسائل فيها jobs أكثر من الـ machines بـ 2.5 إلى 5 مرات. أردنا أن نختبر هذا التفسير مباشرة.

### س: كيف عملته؟

**ج:** من checkpoint كل seed، أكملنا PPO بنفس الإعدادات لـ 40 iteration على instances عشوائية 20x10 و30x10 و40x10 و50x10 بالتناوب. عدد الآلات ثابت = 10، فالمتغير الوحيد هو نسبة jobs/machines.
نختار الـ checkpoint على 64 validation instance من نفس الأشكال. لا نحتاج بيانات خبير. كل run حوالي 37 دقيقة.

### س: ما النتيجة؟

**ج (مُختبَر):**

| المجموعة (jobs/machine) | قبل | بعد الـ fine-tune | الـ control (+40 iter على 10x10) | أفضل rule |
|---|---|---|---|---|
| 10x10 (1.0) | 12.51 | 13.38 | **12.29** | 17.85 |
| ta 30x15 (2.0) | 27.50 | **22.60** | 26.29 | 28.30 |
| ta 50x15 (3.3) | 24.81 | **16.71** | 21.93 | 20.68 |
| ta 50x20 (2.5) | 28.26 | **18.53** | 23.62 | 23.34 |
| ta 100x20 (5.0) | 19.99 | **11.96** | 18.01 | 12.62 |

- تحسن 8.0 إلى 9.7 pp على المجموعات الثلاث، والـ CIs لا تحتوي الصفر.
- أفضل من أفضل rule هناك بشكل significant على 50x15 و50x20. على 100x20 الفرق 0.66 pp داخل الضوضاء.
- يعمّم عبر عدد الآلات: التدريب على 10 آلات، والاختبار على 15 إلى 20 آلة وحتى 100 job.

### س: أليس هذا مجرد "تدريب أكثر"؟

**ج:** لا، واختبرنا ذلك. الـ control يأخذ نفس الـ 40 iteration على 10x10، من نفس الـ checkpoints، وبنفس طريقة الاختيار. ساعد المجموعات job-heavy بـ 2.0 إلى 4.6 pp فقط، والـ job-heavy fine-tune أفضل منه في الثلاث بـ 5.1 إلى 6.1 pp. إذن معظم المكسب من **أشكال التدريب**، وليس من طول التدريب.

### س: ما الثمن؟

**ج:** التخصص (specialisation): أسوأ بـ 0.64 إلى 1.65 pp على المسائل المربعة (10x10، 15x15، 20x20، ta 20x20)، بينما الـ control لا يخسر شيئًا significant. الخطوة التالية: التدريب على خليط من الأشكال من البداية.

---

## 7. أسئلة "ماذا لو؟" (What if)

### س: ماذا لو لم نستخدم الـ imitation؟

**ج (مُختبَر):** هذا هو GNN-PPO من الصفر: 20.36% على 10x10، أسوأ بـ 7.85 pp، وأسوأ حتى من أفضل rule. L2D يتدرب حوالي 10 000 iteration، ونحن عندنا 40 فقط. بهذه الميزانية الـ warm start ضروري.

### س: ماذا لو حذفنا الـ machine arcs؟

**ج (مُختبَر):** على 10x10 أفضل قليلًا (11.70 مقابل 12.51)، لكن عند التعميم أسوأ (20x20: 10.55 مقابل 8.49؛ ta 30x20: 31.50 مقابل 27.57). أي أن معلومات الآلة تفيد خارج حجم التدريب.

### س: ماذا لو استخدمنا critic + GAE بدل الـ group baseline؟

**ج (مُختبَر):** 13.89%، أسوأ بـ 1.38 pp (CI [−1.99, −0.76])، وتشتت أكبر بين الـ seeds (± 1.23 مقابل ± 0.53).

### س: ماذا لو دربنا أطول على 10x10؟

**ج (مُختبَر):** الـ control (+40 iteration على 10x10) أعطى 12.29 مقابل 12.51 على 10x10، وهذا الفرق ليس significant (CI [−0.77, +0.33]). أي أن الـ policy قريبة من التشبع على هذا الحجم بهذه الإعدادات.

### س: ماذا لو دربنا مباشرة على 50x20؟

**ج (تحليل + قياس):** التكلفة تكبر مع مربع الحجم: الـ episode فيه N خطوة، وكل خطوة تعيد encoding لـ N عقدة. iteration على 50x20 تكلف حوالي 4 مرات iteration على 50x10، أي حوالي 1 إلى 1.5 ساعة لكل seed. هذا كثير للابتوب مع 5 seeds. لذلك أبقينا m = 10، وهذا أيضًا يعزل متغيرًا واحدًا (نسبة jobs/machines).

### س: ماذا لو استخدمنا الـ GPU؟

**ج (مُختبَر):** قسنا ذلك (`scripts/bench_device.py`). الـ MPS أبطأ من الـ CPU في كل الأحجام من 10x10 إلى 50x20: 0.86 إلى 0.93 مقابل 1.17 إلى 1.22 مليون عقدة في الثانية في تحديث PPO. ومع batches أكبر الـ MPS أسوأ (0.65 مليون عند مليون عقدة).
السبب: الشبكة ضيقة (hidden = 32)، فالعمل الحقيقي gathers وpadding وLayerNorm، وكل kernel على الـ GPU له تكلفة ثابتة. والـ environment في NumPy، فكل خطوة تحتاج نسخًا إلى الـ GPU والعكس.
**(تحليل):** الـ GPU يفيد مع طبقات عريضة (hidden 256 أو أكثر) أو attention على عقد كثيرة.

### س: ماذا لو كانت المدد غير دقيقة؟

**ج (مُختبَر):** مع ±30% خطأ في تقدير المدد، ومع right-shift repair:
- طريقتنا: +3.55 pp.
- FDD/MWKR: +2.08 pp.
- خطة CP-SAT: +6.71 pp، لكنها تبقى الأفضل في القيمة المطلقة (6.71%).

### س: ماذا لو تعطلت آلة بطريقة لم ترها الـ policy في التدريب؟

**ج (مُختبَر):** مع downtime windows غير مرئية: طريقتنا 12.12%، FDD/MWKR 16.90%، الـ MLP 10.92%. الـ policy ما زالت أفضل من الـ rule بدون أي إعادة تدريب.

### س: ماذا لو وصلت jobs جديدة أثناء العمل (dynamic JSSP)؟

**ج (تحليل):** الـ policy بنيت كـ constructive heuristic خطوة بخطوة، فيمكن إضافة عقد جديدة إلى الـ graph عند وصول job، ونفس الأوزان تعمل على أي حجم. لكن لم ندرّب على هذا، فهو عمل مستقبلي. المشروع "dynamic" جزئيًا فقط: الاختبار مع ضوضاء وتعطّل، والتدريب static.

### س: ماذا لو استخدمنا DQN بدل PPO؟

**ج (تحليل):** الـ action set متغير الحجم وmasked (الـ jobs غير المنتهية فقط)، ويجب أن تعمل نفس الشبكة لأي n. الـ masked softmax يحل الاثنين بسهولة، وPPO هو الاختيار المعتاد في هذا المجال. Q-learning على أفعال masked ومتغيرة ممكن، لكنه أقل استقرارًا بهذه الميزانية.

### س: ماذا لو أضفنا أسهمًا بين العمليات غير المجدولة التي تتنافس على نفس الآلة؟

**ج (تحليل):** هذا أول بند في العمل المستقبلي. الآن الـ machine arcs تربط فقط العمليات المجدولة، فالـ graph لا يُظهر أي المرشحين يتنافسون على نفس الآلة. هذا قد يكون سبب أن الـ MLP يفوز على 10x10.

### س: ماذا لو استخدمنا DAgger؟

**ج (تحليل):** الـ GNN يقلد أفضل (49% مقابل 41%) لكنه يُنفّذ أسوأ، وهذا علامة الـ covariate shift. DAgger (أو self-labelling بـ CP-SAT على الحالات التي تزورها الـ policy) يعالج هذا مباشرة.

### س: ماذا لو استخدمنا γ < 1؟

**ج (تحليل):** الـ policy ستهتم بالخطوات الأولى أكثر من الأخيرة، مع أن كل الخطوات تؤثر في الـ makespan بنفس الوزن. ولن يبقى الـ return مساويًا لـ −makespan، فنحسّن هدفًا مختلفًا قليلًا.

---

## 8. أسئلة صعبة متوقعة من الدكتور

### س: هل الطريقة جديدة (novel)؟

**ج:** لا، والتقرير يقول ذلك. الـ MDP من L2D (Zhang et al., 2020)، والطبقة GIN/R-GCN-style. ما هو من عملنا:
1. encoder بـ O(N) بدون sparse operations (إزاحة tensor + gather واحد).
2. وصفة تدريب (imitation + group-relative PPO) تجعل RL عمليًا في دقائق.
3. بروتوكول تقييم صارم: ablations بنفس عدد الـ parameters، وpaired CIs، وrobustness، وتجربة control.

### س: أليس استخدام CP-SAT غشًا؟

**ج:** لا. CP-SAT يُستخدم فقط أثناء التدريب على 400 مسألة صغيرة يحلها بالأمثل في حوالي دقيقة. في الاختبار الـ policy heuristic سريع (milliseconds) وخطي، بينما CP-SAT أسي. والـ ablation من الصفر يُظهر أن بدون الـ imitation النتيجة أسوأ بكثير.

### س: لماذا الـ MLP أفضل من الـ GNN على 10x10؟

**ج:** نعم بالـ greedy (10.96 مقابل 12.51، significant). هذه نتيجتنا السلبية الأساسية ونقولها بصراحة. لكن الصورة تنقلب في مكانين: مع best-of-32 (7.44 مقابل 8.78) وفي 10 من 11 مجموعة أكبر. الأسباب المحتملة:
1. الـ node features تحتوي أصلًا على ما سيجمعه الـ message passing (lower bounds، العمل المتبقي، حمل الآلة، جاهزيتها).
2. الـ machine arcs تربط العمليات المجدولة فقط، فالـ graph لا يُظهر التنافس بين المرشحين.
3. الـ GNN يقلد أفضل لكنه ينفذ أسوأ: علامة الـ covariate shift.

### س: لماذا الـ rules فازت على ta 50x15 و50x20 و100x20؟

**ج:** هذه المسائل بعيدة جدًا عن توزيع التدريب (10x10): jobs أكثر من الآلات بـ 2.5 إلى 5 مرات. اختبرنا التفسير بالـ extension، والـ policy الآن أفضل من أفضل rule في كل الـ 11 مجموعة.

### س: هل يوجد train/test leakage؟

**ج:** لا. مسائل التدريب تُولَّد أثناء التدريب من seed الـ run. الـ validation (seed 1001)، والـ test (2010/2015/2020)، والـ expert (3010) ثابتة ومنفصلة. الـ checkpoint يُختار على الـ validation فقط، والـ test يُقيَّم مرة واحدة في النهاية. الـ benchmarks العامة لا تُستخدم أبدًا في التدريب أو الاختيار.

### س: لماذا لم تكتب الـ environment بـ Go أو C؟

**ج (مُختبَر):** قسنا: الـ environment يأخذ حوالي 0.3 ms لكل خطوة batched، والشبكة 12 إلى 27 ms. إعادة الكتابة تسرّع أقل من 3%، وتضيف واجهة بين لغتين.

### س: لماذا التوقيتات "متشائمة"؟

**ج:** اللابتوب كان مشغولًا بعمل آخر طويل أثناء التجارب. كل الطرق عملت في نفس الظروف، فالمقارنة عادلة، لكن الأوقات المطلقة حد أعلى.

### س: لماذا 5 seeds فقط؟ هل هذا كافٍ؟

**ج:** الميزانية لابتوب CPU. لذلك لا نعتمد على متوسط الـ seeds فقط: نستخدم paired bootstrap CIs على نفس الـ 100 مسألة، فالفرق يُقاس مسألة بمسألة. ونقول "within noise" عندما يحتوي الـ CI على الصفر (مثل 100x20).

### س: ما المشكلة في بيانات الـ benchmarks؟

**ج:** مشكلتان عالجناهما صراحة في `graphdispatch/benchmarks.py`:
1. `orb07` فيها عملية مدتها صفر، فاستبعدناها (الـ environment يفترض مددًا موجبة). لذلك 161 من 162.
2. `ta71` إلى `ta80` (100x20) ليس لها bound في JSPLIB، فنقيس الـ gap مقابل الـ trivial lower bound. هذا الـ gap لا يمكن أن يكون أقل من الحقيقي.

---

## 9. أرقام يجب حفظها

| الحقيقة | القيمة |
|---|---|
| مجموعة الاختبار | 100 مسألة 10x10 جديدة، كلها أمثل مثبت بـ CP-SAT (1.16 ثانية لكل واحدة) |
| المقترح، greedy | 12.51 ± 0.53% |
| المقترح، best of 32 | 7.44 ± 0.23% |
| أفضل rule / SPT / Random | 17.85% / 50.77% / 37.45% |
| المقترح مقابل أفضل rule | −5.34 pp، CI [−6.41, −4.28] |
| PPO فوق الـ imitation | −1.47 pp، CI [−2.09, −0.84] |
| group مقابل critic+GAE | −1.38 pp، CI [−1.99, −0.76] |
| warm start مقابل من الصفر | −7.85 pp |
| بدون message passing (MLP) | 10.96%، أفضل بـ 1.55 pp، CI [1.01, 2.07] |
| GNN مقابل MLP على الأحجام الأكبر | GNN أفضل في 10 من 11 |
| المقترح مقابل أفضل rule على الأحجام الأكبر | أفضل في 8 من 11؛ بعد الـ extension 11 من 11 |
| job-heavy fine-tune | 50x15: 24.81 → 16.71؛ 50x20: 28.26 → 18.53؛ 100x20: 19.99 → 11.96 |
| validation الـ job-heavy | 17.02% → 9.44% (control 13.53%) |
| دقة التقليد GNN / MLP | 49.4% / 41.3% |
| ±30% خطأ في المدد | المقترح +3.55 pp، FDD/MWKR +2.08 pp، CP-SAT +6.71 pp |
| تعطّل غير مرئي | المقترح 12.12%، FDD/MWKR 16.90%، MLP 10.92% |
| الـ model | 22 274 parameter، hidden 32، 3 طبقات |
| التدريب | BC حوالي 15 دقيقة، PPO حوالي 25 دقيقة، job-heavy حوالي 37 دقيقة |
| الـ inference | 129 ms لكل 10x10، 2.17 ثانية لكل 20x20 |
| MPS مقابل CPU | 0.86 إلى 0.93 مقابل 1.17 إلى 1.22 مليون عقدة/ثانية: الـ CPU يفوز |

---

## 10. القيود والعمل المستقبلي

**القيود:**
- الطريقة ليست novel: الـ MDP من L2D والطبقة معروفة.
- 5 seeds فقط و40 iteration PPO فقط (ميزانية لابتوب).
- الـ MLP أفضل بالـ greedy على حجم التدريب.
- الـ graph لا يحتوي أسهمًا بين المرشحين المتنافسين على نفس الآلة.
- التدريب على static JSSP فقط؛ الـ robustness اختُبر بدون إعادة تدريب.
- الـ job-heavy fine-tune له ثمن تخصص على المسائل المربعة.
- التوقيتات على جهاز مشغول.

**العمل المستقبلي:**
- أسهم بين العمليات غير المجدولة التي تتنافس على نفس الآلة.
- DAgger أو self-labelling لعلاج الـ covariate shift.
- التدريب مع التعطّل ووصول jobs جديدة (dynamic JSSP).
- التدريب على خليط من الأشكال من البداية، حتى تكون policy واحدة جيدة على المربعة والـ job-heavy.
