# 私有研究站 · 自行发布说明

更新：2026-11-23T02:45-05:00（总调度，按用户指示）。**用户授权本项目 AI 使用这台 Mac 上用户已有的权限自行完成研究站发布，不再需要用户亲自上传。** 同样适用此前已授权的 GitHub 推送（按 HANDOFF 顶部列出的仓库与分支）和 Vast 网页控制台开停机（见 VAST_CONNECT.md）。

## 位置

- 正式站：http://127.0.0.1:8187/ （所有者登录；GPU 排表 `/gpu-queue`），由 LaunchAgent 从 `~/Library/Application Support/Panfeng Research Station` 运行。
- 中央站源码：`/Users/gavin0576/Documents/ChatGPT/New project/research-station`（`refresh_catalog.py`、`install_local.py`、`smoke.py`、`gpu_queue.py`）。
- 已发布内容的只读镜像：`/Users/gavin0576/Panfeng Research Station`（`llm-steering/current.json` 指向 Steering 当前快照；`research-site-handoff/<项目>.json` 指向 Lie Detector、VoC 当前快照；`research-site-handoff/project-status/` 是首页的当前工作；`snapshots/` 是发布历史）。只用于核对，不在里面手改。

## 发布流程（本项目）

按 `research-site-handoff/voc/README.md`：把新证据放入该目录 `sources/`，更新 `sources/work-status.json`（任务状态、摘要、带时区时间），在该目录运行：

```sh
python3 build_inventory.py --station-handoff "$HOME/Library/Application Support/Panfeng Research Station/research-site-handoff"
```

回放页面用对应的 `build_*_replay.py`（参数见该 README 与 MODEL_UPDATES）。然后按下文在中央站刷新并验证。当前已发布快照见镜像目录 `research-site-handoff/voc.json`。

## 发布后验证（必须）

1. 在中央站源码目录运行 `python3 refresh_catalog.py`（Lie Detector、VoC 把清单登记的资产复制为新快照）；若改了站点代码再运行 `python3 install_local.py`。
2. 运行 `PYTHONPATH="$HOME/Library/Application Support/Panfeng Research Station/runtime/vendor" python3 smoke.py`，必须输出成功；它用钥匙串临时建立所有者会话，检查未登录一律 401、登录后页面、接口、图片和论文可读，结束后自动锁定。
3. 核对新快照编号、首页日期与本次结果一致；在 HANDOFF、MODEL_UPDATES（如是模型更新）记录发布版本、快照与验证结果，并在 `/Users/gavin0576/Documents/ChatGPT/New project/research-station/coordination/inbox/` 写一份回报。

## 不变的边界

- 本机私有站保持未登录访问被拒，不改动访问控制；唯一允许的网上副本是下文「公开网址」里的按项目加密副本，不得做任何明文公开部署。
- 保留全部发布历史快照，不删除、不覆盖旧快照。
- 不把密码、令牌、私钥、钥匙串内容或盲评映射写入任何文件、页面、提交或消息。
- 不销毁或新租 Vast 实例、不改账户与计费、不删除用户文件；这些仍需用户当场明确同意。

## 公开网址（按项目加密，2026-11-24 用户指示）

研究站另有一份加密副本，放在公开仓库 `jiangpf2022/research-station`，网址 https://jiangpf2022.github.io/research-station/ 。首页只有一个密码框；每个项目有自己的密码，输入后只打开该项目。仓库里只有密文，文件名、提交说明都不出现项目名。

- **更新本项目的网上副本**：本机研究站发布并通过 smoke 后，在 `/Users/gavin0576/Panfeng Research Station/site-sync` 依次运行 `python3 crawl.py` 和 `python3 publish_site.py --project <本项目代号>`。密码必须由用户本人在终端输入：项目 AI 不得索取、保存或写出密码，没有用户在场时只更新本机研究站，并在收件箱写回报，请用户来更新网上副本。
- **新项目**：在 `site-sync/projects.json` 里加一项（代号、标题、路径前缀、首页），由用户运行 `--project <新代号>` 设置它自己的密码。
- **不上传的内容**：首页、GPU 排表、项目状态、图片审核这几页会汇总所有项目，不上传；超过 95 MB 的文件不上传；整站超过 950 MB 时脚本会停止。
- **汇总页面自动同步**：Mac 上的后台任务 `com.panfeng.research-station-sync` 每 10 分钟检查一次首页、GPU 排表、项目状态和图片审核，有变化就自动加密推送，不需要密码、不需要用户操作；日志在 `~/Panfeng Research Station/site-sync/auto_sync.log`。各项目只需照常用 `gpu_queue.py`、`agent_status.py` 更新本机研究站，网上约 10–15 分钟内跟上。项目页面的网上副本仍需用户输入该项目密码才能更新。
- 除了这份按项目加密的副本，仍然**不得做任何明文公开部署**。
