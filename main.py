"""Memory Brain v0.1 — local command-line entry point."""
import argparse
from contextlib import closing
from dataclasses import asdict
from datetime import datetime
import json
import math
import os
from pathlib import Path
import sys
import time

from brain.console import configure_output
from brain.domain import Claim, Question, entity


def emit(value):
    print(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), flush=True)


def timestamp(value):
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise argparse.ArgumentTypeError("事件时间需要 UTC 偏移，例如 2026-01-01T10:00:00+08:00")
    return parsed.timestamp()


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--state", type=Path, help="主体的本地状态目录，默认 state，纯记忆模式默认 state/personal")
    p.add_argument("--memory-only", action="store_true", help="独立记忆模型，只记录个人经历，不加载预训练语言模型")
    p.add_argument("--weights", type=Path, help="直接加载独立记忆权重，默认只读，chat --learn 可持续更新")
    p.add_argument("--concepts", type=Path, help="只读概念快照，离线判断类别或查询已保留的对象属性")
    p.add_argument("--model-dir", type=Path, default=Path(os.environ.get(
        "ACA_MODEL_DIR", Path(__file__).parent / ".models/qwen2.5-0.5b-instruct")))
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    cmds = p.add_subparsers(dest="command", required=True)
    cmds.add_parser("probe", help="实测显存、冻结参数数量与基础语言损失")
    gpt = cmds.add_parser("gpt", help="通过本机 Codex 单独提问，不打开记忆库")
    gpt.add_argument("question")
    language = cmds.add_parser("language", help="单独调用冻结语言模型，不打开主体或记忆库")
    language.add_argument("prompt", help="本次输入，不保留对话历史")
    talk = cmds.add_parser("chat", help="本地记忆会话，普通问题交给本机 Codex")
    talk.add_argument("--offline", action="store_true", help="禁用自动和手动的 Codex 提问")
    talk.add_argument("--learn", action="store_true", help="在对话中持续更新个人记忆权重，无需数据库或手动巩固")
    talk.add_argument("--personalize", action="store_true", help="在独立的 v0.3 学习主体上启用个人选择")
    talk.add_argument("--semantics", choices=["chars", "context"],
                      help="离线学习个人表达。chars 无需底座，context 使用本地冻结底座")
    talk.add_argument("--discover", action="store_true",
                      help="配合 --semantics，离线记录未识别短句与随后选择，跨日核验后询问")
    talk.add_argument("--linked", type=Path, help="使用已显式绑定的 v0.3 学习权重文件")
    talk.add_argument("--local-answers", action="store_true", help="v0.3 的公共问题交给 --model-dir 的本地冻结模型")
    talk.add_argument("--policy", choices=["off", "rules"], help="个人行为对照，默认 rules")
    talk.add_argument("--no-render", action="store_true", help="保留提供方原始答复")
    talk.add_argument("--no-habits", action="store_true", help="关闭习惯候选与习惯应用")
    talk.add_argument("--all-days", action="store_true", help="提出习惯候选时比较全部日期")
    style = talk.add_mutually_exclusive_group()
    style.add_argument("--active", action="store_true", help="在 --learn 中主动选择待核实的观察，普通输入只在本地处理")
    style.add_argument("--challenge", action="store_true", help="在 --learn 中主动质疑已有判断，寻找反例")
    talk.add_argument("--budget", type=int, help="主动求证或证伪每轮最多提出的问题数，默认 3，范围 1 至 32")
    talk.add_argument("--language-model-dir", type=Path, help="为 /语言 指定独立底座，默认另载同一路径")
    talk.add_argument("--source", default="local-chat", help="本客户端的来源名称")
    talk.add_argument("--jsonl", action="store_true", help="每行输出一个 UTF-8 JSON 对象")
    talk.add_argument("--clarify", action="store_true", help="试用间接问法和单轮澄清，不回退到原文检索")
    for name, action in (("bind-learning", "绑定"), ("unbind-learning", "解绑")):
        link = cmds.add_parser(name, help=f"预览或确认{action}当前主体与学习权重。默认只读预览")
        link.add_argument("file", type=Path, help="v0.3 学习权重文件")
        link.add_argument("--confirm", help="上次预览返回的核对码")
        if name == "bind-learning":
            link.add_argument("--share", nargs="+", choices=["style", "progress", "habits", "profile"],
                              help="授权的个人字段，默认全部。修改范围前须先解绑")
    explore = cmds.add_parser("explore", help="只读选出下一问，指定已审核参考记忆时主动查证并学习")
    focus = explore.add_mutually_exclusive_group()
    focus.add_argument("--target", help="只核实这个对象的属性，名称不加书名号")
    focus.add_argument("--question", help="只核查这个属性问题，默认补查缺项，证伪时允许重查已知项")
    explore.add_argument("--challenge", action="store_true", help="寻找可推翻已有判断的观察，默认只读")
    explore.add_argument("--apply", action="store_true", help="将本次证伪的明确复核写入记忆，需要已审核的参考及来源")
    explore.add_argument("--budget", type=int, help="最多查证次数，默认 3，范围 1 至 32")
    explore.add_argument("--reviewed", type=Path, help="允许从这份已审核的独立主记忆或双通路快照学习")
    explore.add_argument("--source", help="参考来源名称，与 --reviewed 同时提供")
    explore.add_argument("--witness", type=Path, help="证伪时再用一份独立参考交叉核对，只接纳两份一致的观察")
    explore.add_argument("--witness-source", help="第二份参考的来源名称，与 --witness 同时提供")
    put = cmds.add_parser("remember", help="记录一条有来源的经历")
    put.add_argument("text")
    put.add_argument("--source", required=True)
    put.add_argument("--request-id", help="同一来源重试同一请求时复用，可避免重复写入")
    put.add_argument("--origin", choices=["user", "reviewed", "external", "inference", "simulation"],
                     default="user")
    put.add_argument("--confidence", type=float, default=1)
    put.add_argument("--importance", type=float, default=0.8)
    put.add_argument("--at", type=timestamp)
    put.add_argument("--claim", nargs=3, metavar=("SUBJECT", "RELATION", "VALUE"))
    put.add_argument("--negative", action="store_true", help="为显式三元组设置否定极性")
    ask = cmds.add_parser("ask", help="查询当前记忆，可回退到已巩固知识")
    ask.add_argument("question")
    ask.add_argument("--key", nargs=2, metavar=("SUBJECT", "RELATION"))
    trace = cmds.add_parser("explain", help="只读追踪独立记忆的回忆、拒答和来源，可在副本上干预")
    trace.add_argument("question")
    trace.add_argument("--sequence", type=int, help="本次解码序列编号，从 0 开始")
    trace.add_argument("--position", type=int, help="要复算的符号位置，从 0 开始")
    trace.add_argument("--verify-input", help="核对对应写入时的用户输入摘要")
    trace.add_argument("--sample-reply", help="在 v0.3 权重上追踪本地呈现，使用给定的公共答复，不联网")
    trace.add_argument("--intervene", action="store_true", help="仅在内存副本中屏蔽输出连接并恢复")
    trace.add_argument("--units", nargs="+", type=int, help="指定要屏蔽的隐藏单元编号")
    trace.add_argument("--control", help="干预时提供另一字段或另一组功能的对照问题")
    concepts = cmds.add_parser("consolidate-concepts", help="从独立记忆归纳层级并训练新的只读概念快照")
    concepts.add_argument("path", type=Path, help="新的 safetensors 文件，不覆盖已有文件")
    concepts.add_argument("--steps", type=int, default=180)
    concepts.add_argument("--self-supervised", action="store_true", help="从经历直接学习，不用统计分组作训练目标")
    variant = concepts.add_mutually_exclusive_group()
    variant.add_argument("--refine", action="store_true", help="自监督训练后再优化隐单元，试验不完整的经历")
    variant.add_argument("--evidence", action="store_true", help="自监督学习重叠类别，区分证据不足和互斥")
    concepts.add_argument("--corroborate", action="store_true", help="配合 --evidence 复核互斥依据和漏记的成员")
    concepts.add_argument("--details", action="store_true", help="配合 --evidence 独立保留各对象的实测属性和例外")
    raw = cmds.add_parser("recall", help="通过神经线索检索原始经历和来源")
    raw.add_argument("cue")
    raw.add_argument("--limit", type=int, default=5)
    fast_mode = cmds.add_parser("fast-readout", help="查看或设置此主体的快速关联读出")
    fast_mode.add_argument("method", choices=["hebb", "competitive8"], nargs="?")
    audit = cmds.add_parser("history", help="按真实事件时间审阅经历，可脱离底座运行")
    audit.add_argument("--subject")
    audit.add_argument("--relation")
    audit.add_argument("--id", type=int)
    sem = cmds.add_parser("semantic", help="只加载底座和局部参数进行推断")
    sem.add_argument("question")
    sem.add_argument("--key", nargs=2, metavar=("SUBJECT", "RELATION"), help="按已指定的人物和关系查询局部参数")
    sem.add_argument("--then", help="使用第一个答案继续查询指定关系，如 类别")
    train = cmds.add_parser("consolidate", help="训练候选参数并验证，再决定是否启用")
    train.add_argument("--steps", type=int, default=180)
    train.add_argument("--recipe", choices=["linear", "contrastive", "binding", "typed_binding", "content"], help="选择局部参数训练方式")
    train.add_argument("--update-mode", choices=["full", "local"], help="绑定读出可只训练发生变化的值")
    train.add_argument("--limit", type=int, help="本批最多加入几个新关系组")
    migrate = cmds.add_parser("migrate", help="使用 --model-dir 指定的新底座，在全新目录重建同一身份")
    migrate.add_argument("--to", required=True, type=Path, help="迁移目标目录")
    migrate.add_argument("--steps", type=int, default=180)
    worker = cmds.add_parser("worker", help="独立于聊天输入执行后台重放")
    worker.add_argument("--interval", type=float, default=60)
    worker.add_argument("--mode", choices=["background", "rest"], default="background")
    worker.add_argument("--once", action="store_true")
    cmds.add_parser("versions", help="查看历次训练来源、参数摘要和评估")
    export = cmds.add_parser("export-weights", help="导出当前个人记忆的独立内容权重")
    export.add_argument("path", type=Path, help="新 safetensors 文件路径，不覆盖已有文件")
    rollback = cmds.add_parser("rollback", help="切换到经过验证的局部权重版本")
    rollback.add_argument("version", type=int)
    weaken = cmds.add_parser("weaken", help="衰减一条经历的快速连接")
    weaken.add_argument("id", type=int)
    weaken.add_argument("--factor", type=float, required=True)
    return p


def _personal(args, store, gpt, **options):
    from brain.personal_session import PersonalSession
    if args.local_answers:
        from brain.language import PublicLanguage
        options["local_answers"] = PublicLanguage(args.model_dir, args.device, require_end=args.discover)
    options.update(policy=args.policy or "rules", render=not args.no_render,
                   habits=not args.no_habits, window=None if args.all_days else 30)
    if args.semantics:
        from brain.meaning_session import MeaningSession
        if args.semantics == "context":
            from brain.backbone import FrozenBackbone
            from brain.meaning_encoder import ContextEncoder
            local = options.get("local_answers")
            encoder = ContextEncoder(local.language.backbone if local else FrozenBackbone(args.model_dir, args.device))
        else:
            from brain.episodic import EpisodeEncoder
            encoder = EpisodeEncoder()
        if args.discover:
            from brain.discovery_session import DiscoverySession
            return DiscoverySession(store, encoder, gpt=gpt, **options)
        return MeaningSession(store, encoder, gpt=gpt, **options)
    return PersonalSession(store, gpt, **options)


def _behavior_options(args):
    return args.policy or args.no_render or args.no_habits or args.all_days or args.local_answers or args.semantics


def run_weights(args):
    if args.command == "explore":
        from brain.investigation import DEFAULT_BUDGET, investigate
        from brain.live_weights import LiveWeights
        if (args.reviewed is None) != (args.source is None):
            raise ValueError("请同时提供 --reviewed 和 --source，或同时省略以只读选问。")
        store = LiveWeights(args.weights, args.source if args.source is not None else "preview")
        emit(investigate(store, reviewed=args.reviewed, target=args.target, goal=args.question,
                         challenge=args.challenge, apply=args.apply,
                         witness=args.witness, witness_source=args.witness_source,
                         budget=args.budget if args.budget is not None else DEFAULT_BUDGET))
        return 0
    if args.command == "consolidate-concepts":
        if args.self_supervised:
            from brain.experience_training import learn_experiences
            report = learn_experiences(args.weights, args.path, steps=args.steps, refine=args.refine,
                                       evidence=args.evidence, corroborate=args.corroborate, details=args.details)
        else:
            from brain.concept_training import consolidate_concepts
            report = consolidate_concepts(args.weights, args.path, steps=args.steps)
        emit(report)
        return 0
    from brain.weights import load_weights
    if args.command == "explain":
        if args.sample_reply is not None:
            from brain.service_trace import trace_service
            emit(trace_service(args.weights, args.question, args.sample_reply, sequence=args.sequence,
                               position=args.position, verify_input=args.verify_input, intervene=args.intervene,
                               units=args.units, control=args.control))
            return 0
        from brain.explanation import explain
        emit(explain(args.weights, args.question, sequence=args.sequence, position=args.position,
                     verify_input=args.verify_input, intervene=args.intervene, units=args.units, control=args.control))
        return 0
    if args.command == "chat":
        gpt = None
        if not args.offline:
            from codex_qa import ask_codex
            gpt = ask_codex
        if args.learn:
            from brain.live_session import DEFAULT_BUDGET, chat_learning
            from brain.live_weights import LiveWeights
            personal = None
            if args.personalize:
                from brain.service_store import ServiceStore
                store = ServiceStore(args.weights, args.source)
                personal = _personal(args, store, gpt)
            else:
                store = LiveWeights(args.weights, args.source)
            chat_learning(store, sys.stdin, sys.stdout, json_lines=args.jsonl, gpt=gpt, active=args.active,
                          challenge=args.challenge, personal=personal,
                          budget=args.budget if args.budget is not None else DEFAULT_BUDGET)
        else:
            model = load_weights(args.weights)
            if model.format == "aca-content-v4":
                from brain.live_session import chat_learning
                from brain.service_store import ServiceStore
                store = ServiceStore(args.weights, "read-only", read_only=True)
                chat_learning(store, sys.stdin, sys.stdout, json_lines=args.jsonl, gpt=gpt,
                              personal=_personal(args, store, gpt))
            else:
                if _behavior_options(args):
                    raise ValueError("行为对照需要 v0.3 学习主体。")
                from brain.dialogue import chat_weights
                chat_weights(model, sys.stdin, sys.stdout, json_lines=args.jsonl, gpt=gpt)
    else:
        if args.command == "semantic" and args.then:
            raise ValueError("纯记忆不执行知识推理。")
        key = Question(entity(args.key[0]), args.key[1]) if args.key else None
        model = load_weights(args.weights)
        if model.format == "aca-content-v4" and key is None:
            from brain.service_trace import read_service
            emit(read_service(args.weights, args.question))
        else:
            emit(model.answer(args.question, key=key))
    return 0


def run_concepts(args):
    from brain.experience_weights import snapshot_namespace
    ask = args.command == "ask" and not args.key
    chat = args.command == "chat" and not (args.learn or args.clarify or args.language_model_dir)
    explain = args.command == "explain"
    if not (ask or chat or explain):
        raise ValueError("概念快照仅支持 ask、explain 和只读离线 chat。")
    if explain and args.verify_input is not None:
        raise ValueError("概念快照没有原句摘要，请在原记忆上核对。")
    namespace = snapshot_namespace(args.concepts)
    if namespace == "dual":
        from brain.dual_weights import load_dual as load_concepts
        if explain:
            from brain.dual_explanation import explain_dual as explain_concepts
    elif namespace == "evidence":
        from brain.evidence_weights import load_evidence as load_concepts
        if explain:
            from brain.evidence_explanation import explain_evidence as explain_concepts
    elif namespace == "experience":
        from brain.experience_weights import load_experiences as load_concepts
        if explain:
            from brain.experience_explanation import explain_experiences as explain_concepts
    else:
        from brain.concept_weights import load_concepts
        if explain:
            from brain.concept_explanation import explain_concepts
    if explain:
        emit(explain_concepts(args.concepts, args.question, sequence=args.sequence, position=args.position,
                              intervene=args.intervene, units=args.units, control=args.control))
    elif ask:
        emit(load_concepts(args.concepts).answer(args.question))
    else:
        from brain.dialogue import chat_concepts
        chat_concepts(load_concepts(args.concepts), sys.stdin, sys.stdout, json_lines=args.jsonl)
    return 0


def run(args):
    if args.command == "explain" and args.concepts and args.sample_reply is not None:
        raise ValueError("--sample-reply 仅用于 v0.3 学习主体。")
    if args.command == "chat":
        if args.discover and not args.semantics:
            raise ValueError("--discover 需要 --semantics chars 或 context。")
        if args.semantics and (not args.offline or args.linked or args.policy == "off" or args.concepts):
            raise ValueError("--semantics 需要独立离线主体，不能与绑定、关闭个性化或概念快照混用。")
        if args.personalize and (not args.learn or args.active or args.challenge or args.concepts is not None):
            raise ValueError("--personalize 需要 chat --learn，不能与探索、证伪或概念快照混用。")
        if args.linked and (args.learn or args.personalize or args.weights or args.concepts):
            raise ValueError("--linked 只用于普通会话，不能与其他学习入口混用。")
        if _behavior_options(args) and not (args.personalize or args.linked or (args.weights and not args.learn)):
            raise ValueError("行为对照需要启用个人学习。")
    if args.command == "chat" and (args.active or args.challenge) and not args.learn:
        raise ValueError("--active 或 --challenge 需要配合 --learn。")
    if args.command == "chat" and args.budget is not None and not (args.active or args.challenge):
        raise ValueError("--budget 需要配合 --active 或 --challenge。")
    if args.command == "consolidate-concepts" and args.details and not args.evidence:
        raise ValueError("--details 需要配合 --evidence。")
    if args.command == "consolidate-concepts" and args.corroborate and not args.evidence:
        raise ValueError("--corroborate 需要配合 --evidence。")
    if args.command == "consolidate-concepts" and (args.refine or args.evidence) and not args.self_supervised:
        raise ValueError("--refine 或 --evidence 需要配合 --self-supervised。")
    if args.command == "explain" and not args.intervene and (args.units or args.control):
        raise ValueError("--units 和 --control 需要配合 --intervene。")
    if args.concepts is not None:
        if args.weights is not None or args.state is not None or args.memory_only:
            raise ValueError("--concepts 只能单独指定。")
        import torch
        torch.set_num_threads(min(4, torch.get_num_threads()))
        return run_concepts(args)
    if args.command in {"explain", "explore", "consolidate-concepts"} or (args.command == "chat" and args.learn):
        if args.weights is not None and args.state is not None:
            raise ValueError("请用 --weights 指定文件，或用 --state 指定目录。")
        if args.weights is None:
            default = "state/learning-v03" if getattr(args, "personalize", False) else "state/learning"
            if getattr(args, "semantics", None):
                default = "state/discovery-v03" if args.discover else "state/meaning-v03"
            args.weights = (args.state or Path(default)) / "memory.safetensors"
    if args.weights is not None:
        if args.command not in {"ask", "semantic", "chat", "explain", "explore", "consolidate-concepts"}:
            raise ValueError("独立权重支持 ask、semantic、chat、explain、explore 和 consolidate-concepts。")
        args.memory_only = True
    if args.state is None:
        args.state = Path("state/personal" if args.memory_only else "state")
    if args.memory_only and args.command in {"migrate", "language", "probe"}:
        raise ValueError("纯记忆模式不加载语言底座。")
    if not args.memory_only and (args.command == "export-weights"
                                 or (args.command == "consolidate" and args.recipe == "content")):
        raise ValueError("训练和导出个人内容权重需要 --memory-only。")
    if args.memory_only and args.command == "chat" and (args.clarify or args.language_model_dir):
        raise ValueError("纯记忆会话使用独立的记忆问法，请移除 --clarify 和 --language-model-dir。")
    if args.command == "gpt":
        from codex_qa import ask_codex
        emit({"event": "gpt", "provider": "codex", "message": ask_codex(args.question)})
        return 0

    if args.command == "history":
        from brain.ledger import audit_history
        rows = audit_history(args.state / "episodes.sqlite3", entity(args.subject) if args.subject else None,
                             args.relation, args.id)
        emit([asdict(event) for event in rows])
        return 0

    import torch
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if args.command in {"bind-learning", "unbind-learning"}:
        from brain.learner_link import binding
        from brain.service_records import SCOPES
        emit(binding(args.state, args.file, scopes=getattr(args, "share", None) or SCOPES,
                     confirm=args.confirm, unlink=args.command == "unbind-learning"))
        return 0
    if args.weights is not None:
        if args.command == "consolidate-concepts" and args.self_supervised:
            torch.set_num_threads(1)
        return run_weights(args)
    if args.command == "language":
        from brain.language import FrozenLanguage
        emit(FrozenLanguage(args.model_dir, args.device)(args.prompt))
        return 0

    from brain.checkpoints import Checkpoints
    from brain.consolidation import consolidate
    from brain.persistence import ConcurrentUpdate
    from brain.runtime import ask, open_brain, parameter_answer

    if args.memory_only:
        from brain.episodic import EpisodeEncoder
        backbone = EpisodeEncoder()
    else:
        from brain.backbone import FrozenBackbone
        backbone = FrozenBackbone(args.model_dir, args.device)
    if args.command == "migrate":
        from brain.migration import migrate
        emit(migrate(args.state, args.to, backbone, steps=args.steps))
        return 0
    if args.command == "probe":
        nll = backbone.language_loss()
        backbone.encode(["一段新的经历。", "我上次提到什么？"])
        emit({**backbone.describe(), "language_nll": nll})
        return 0
    if args.command in {"semantic", "versions", "rollback", "export-weights"}:
        path = args.state / "cortex.sqlite3"
        if not path.is_file():
            raise ValueError("此主体还没有检查点存储，请先记录经历")
        with closing(Checkpoints(path, backbone, readonly=args.command != "rollback")) as store:
            if args.command == "export-weights":
                from brain.weights import export_weights
                snapshot = store.load()
                emit({"checkpoint": snapshot.version, **export_weights(snapshot.head, args.path)})
            elif args.command == "semantic":
                key = Question(entity(args.key[0]), args.key[1]) if args.key else None
                emit(parameter_answer(backbone, store, args.question, args.then, key=key))
            elif args.command == "versions":
                emit(store.versions())
            else:
                store.rollback(args.version)
                emit({"active": store.load().version})
        return 0
    linked = None
    if args.command == "chat" and args.linked:
        from brain.learner_link import linked_store
        linked = linked_store(args.state, args.linked, args.source, signature=backbone.signature)
    with open_brain(args.state, backbone) as (fast, versions):
        if args.command == "chat":
            from brain.session import chat
            language = None
            if not args.memory_only:
                from brain.language import FrozenLanguage
                language = FrozenLanguage(args.language_model_dir or args.model_dir, args.device)
            gpt = None
            if not args.offline:
                from codex_qa import ask_codex
                gpt = ask_codex
            personal = _personal(args, linked, gpt) if linked else None
            chat(backbone, fast, versions, args.source, sys.stdin, sys.stdout,
                 json_lines=args.jsonl, clarify=args.clarify, language=language,
                 gpt=gpt, personal=personal)
        elif args.command == "remember":
            claim = None
            if args.claim:
                subject, relation, value = args.claim
                claim = Claim(entity(subject), relation, value, not args.negative)
            elif args.negative:
                raise ValueError("--negative 需要配合 --claim 使用")
            event_id = fast.remember(args.text, source=args.source, origin=args.origin, confidence=args.confidence,
                                     importance=args.importance, occurred=args.at, claim=claim, request_id=args.request_id)
            emit(asdict(fast.ledger.get(event_id)))
        elif args.command == "ask":
            q = Question(entity(args.key[0]), args.key[1]) if args.key else None
            emit(ask(backbone, fast, versions, args.question, q))
        elif args.command == "recall":
            emit(fast.recall(args.cue, args.limit))
        elif args.command == "fast-readout":
            if args.method:
                fast.ledger.configure_fast(args.method)
            emit({"identity": fast.ledger.identity, "fast_readout": fast.ledger.fast_method()})
        elif args.command == "weaken":
            fast.weaken(args.id, args.factor)
            emit({"episode": args.id, "multiplier": args.factor})
        elif args.command == "consolidate":
            result = consolidate(backbone, fast.ledger, versions, steps=args.steps, limit=args.limit,
                                 recipe=args.recipe, update_mode=args.update_mode)
            emit(result)
            return int(result["status"] == "rejected")
        elif args.command == "worker":
            if not math.isfinite(args.interval) or args.interval <= 0:
                raise ValueError("后台间隔必须为正数")
            settled_at = None
            while True:
                revision = fast.ledger.watermark(), versions.revision()
                if revision != settled_at:
                    try:
                        result = consolidate(backbone, fast.ledger, versions,
                                             limit=2 if args.mode == "background" else None)
                    except ConcurrentUpdate as error:
                        result = {"status": "retry", "reason": str(error)}
                    emit(result)
                    if args.once:
                        return int(result["status"] in {"rejected", "retry"})
                    if result["status"] in {"unchanged", "rejected"}:
                        settled_at = revision
                time.sleep(args.interval)
    return 0


if __name__ == "__main__":
    configure_output()
    try:
        sys.exit(run(parser().parse_args()))
    except KeyboardInterrupt:
        sys.exit(130)
    except (ValueError, OSError, RuntimeError) as error:
        print(str(error), file=sys.stderr)
        sys.exit(2)
