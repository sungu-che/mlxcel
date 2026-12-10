# mlxcel 릴리스

`lablup/mlxcel`에서 릴리스를 내는 메인테이너용 체크리스트입니다. 릴리스는 이 저장소에서 태그를 달고 게시하며, 별도의 릴리스 저장소는 없습니다. 버전은 semver를 따릅니다(`0.10.0`, `0.10.0-beta.1`).

## 비교 대상 태그

- 프리릴리스(`-alpha.N`, `-beta.N`, `-rc.N`)는 직전의 non-canary 태그(stable 또는 프리릴리스)와 비교합니다.
- stable 릴리스는 직전 stable 태그와 비교하며, 해당 changelog 섹션이 같은 라인의 프리릴리스 섹션들을 대체합니다.

## 절차

아래 작업은 모두 `main`의 `chore(release): prepare vX.Y.Z` 커밋 하나에 담습니다.

1. `make bump-version VERSION=X.Y.Z`로 버전을 올립니다. 루트 `mlxcel` crate, 버전을 따라가는 모든 워크스페이스 crate(`mlxcel-core`, `mlxcel-mlx-pin`, `mlxcel-surgery`, `mlxcel-xla`), Helm chart의 `version`과 `appVersion`을 설정한 뒤 `Cargo.lock`을 동기화합니다. 결과는 `make verify-versions`로 확인합니다.
2. 릴리스 빌드로 recipes registry를 다시 생성합니다. macOS에서는 `make recipes-registry`, Linux에서는 `make recipes-registry RELEASE_FEATURES=cuda`를 실행합니다(GB10에서 약 23분). `mlxcel arch --json` 결과로 `recipes/registry/<version>.json`을 쓰고 `recipes/registry/CURRENT`가 가리키는 대상을 바꿉니다. 이전 스냅샷과 family 목록을 비교하고, 사라진 family가 있으면 이유를 설명해야 합니다.
3. `CHANGELOG.md`의 이전 릴리스 위에 `## [vX.Y.Z] - YYYY-MM-DD` 섹션을 추가하고, 하단의 이전 링크 위에 비교 링크(`[vX.Y.Z]: https://github.com/lablup/mlxcel/compare/<previous>...vX.Y.Z`)를 추가합니다. Known Issues 항목은 모두 열려 있는 이슈를 인용해야 합니다.
4. 릴리스 포인터를 갱신합니다. 이 목록을 그대로 믿지 말고 저장소 전체에서 이전 태그와 이전 minor 라인을 grep하십시오.
   - `README.md`: "current `main` branch is vX.Y.Z plus" 줄과 그 아래의 하이라이트 목록.
   - `CITATION.cff`: `version`과 `date-released`.
   - `.github/ISSUE_TEMPLATE/bug_report.yml`: 버전 placeholder.
   - `docs/distributed.md`와 `src/distributed/cluster_handshake.rs`: 이전 릴리스와 새 릴리스는 같은 클러스터를 공유할 수 없다는 안내.
   - `TECHNICAL_REPORTS/README.md`: minor 라인이 바뀔 때의 버전 예시.
   - `SECURITY.md`: stable 릴리스가 새 minor 라인을 여는 경우에만 지원 라인 갱신.
   - `docs/docker.md`, `docs/kubernetes.md`와 이들의 한국어 버전에 있는 첫 릴리스 안내(릴리스를 명시하는 경우).
5. minor 라인이 바뀌면 `make reports-index`를 실행해 방금 출시된 라인의 `TECHNICAL_REPORTS/<X.Y>/README.md` 색인을 만들고 `git add -f`로 스테이징합니다. `TECHNICAL_REPORTS/`는 `.gitignore`에 있어서 일반 `git add`는 건너뛰며, 이 경우 로컬에서는 `make verify-reports-index`가 통과해도 CI의 python tooling job이 실패합니다.
6. 다음 라인의 GitHub 마일스톤이 있는지 확인하고, stable 릴리스 후에는 끝난 마일스톤을 닫습니다.
7. 가벼운 게이트(`make verify-versions`, `make verify-reports-index`, `python3 scripts/ci/check_binary_assets.py`, `cargo fmt --check`)를 실행하고, 커밋한 뒤 `main`에 푸시합니다.
8. 주석이 있는 태그(`git tag -a vX.Y.Z -m vX.Y.Z`)를 만들어 푸시합니다.
9. GitHub 릴리스를 draft로 만듭니다(`gh release create vX.Y.Z --draft --title vX.Y.Z --notes-file <notes>`, alpha·beta·rc는 `--prerelease` 추가). 노트는 H3 섹션 New Features, Improvements, Bug Fixes, CI/CD Improvements, Technical Details, Dependencies, Breaking Changes, Known Issues를 사용하고, 비어 있는 섹션에는 `None`을 씁니다.

## 게시

`.github/workflows/release.yml`은 태그를 푸시할 때가 아니라 릴리스를 게시(publish)할 때 실행됩니다. draft를 게시하면 macOS, Linux CUDA, Windows CUDA 빌드가 시작되고, 각 아카이브가 첨부됩니다(macOS 아카이브에는 `mlx.metallib`이 포함되며, 없으면 빌드가 실패합니다). 또한 SBOM을 생성하고 컨테이너 이미지와 Helm chart를 게시합니다. `workflow_dispatch`로도 실행할 수 있으며, `release_tag`를 비워 두면 업로드 없이 빌드만 합니다.
