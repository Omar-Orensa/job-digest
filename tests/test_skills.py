from conftest import make_assessment

from jobdigest import skills
from jobdigest.select import fit_from_skills

CV = "Skills: Python, C, Golang, Kubernetes, PostgreSQL, JavaScript. Projects where I go beyond the rest."


def lists(matched=(), required=(), preferred=()):
    return make_assessment("j", "Backend", skills_matched=list(matched), skills_missing_required=list(required),
                           skills_missing_preferred=list(preferred))


def test_missing_skill_the_cv_has_is_dropped_through_aliases():
    cleaned, dropped = skills.clean_missing(
        lists(["Python"], ["Go", "K8s", "Postgres", "JS", "Rust"], ["C language"]), CV)
    assert cleaned.skills_missing_required == ["Rust"] and cleaned.skills_missing_preferred == []
    assert dropped == ["Go", "K8s", "Postgres", "JS", "C language"]


def test_missing_skill_in_the_matched_list_is_dropped():
    cleaned, dropped = skills.clean_missing(lists(["Golang", "Kubernetes"], ["Go", "Kafka"], ["k8s"]), "Skills: none")
    assert cleaned.skills_missing_required == ["Kafka"] and cleaned.skills_missing_preferred == []
    assert dropped == ["Go", "k8s"]


def test_snapd_go_required_and_golang_preferred_counts_once():
    # Real v9 answer for "Linux devices software engineer - snapd", with a CV that has no Go.
    cleaned, dropped = skills.clean_missing(lists(["Python", "C"], ["Go", "Linux system-level debugging"], ["Golang"]),
                                            "Skills: Python, C")
    assert cleaned.skills_missing_required == ["Go", "Linux system-level debugging"]
    assert cleaned.skills_missing_preferred == [] and dropped == ["Golang"]
    assert fit_from_skills(cleaned)[0] == 50                          # 2 / (2 + 2), was 2 / (2 + 2 + 0.5) = 44


def test_c_is_dropped_only_when_the_cv_has_c_itself():
    # Real v9 answer for "Linux Devices Software Engineer": "C" listed as missing.
    linux = lists(["Python"], ["Linux kernel/driver development", "embedded systems", "C"])
    assert skills.clean_missing(linux, CV)[0].skills_missing_required == ["Linux kernel/driver development",
                                                                          "embedded systems"]
    assert skills.clean_missing(linux, "Skills: Python, C++, C#")[0].skills_missing_required[-1] == "C"


def test_ordinary_words_in_cv_prose_do_not_count_as_skills():
    assert not skills.in_cv("Go", "I like to go beyond") and skills.in_cv("Go", "Languages: Go")
    assert not skills.in_cv("REST", "the rest of the team") and skills.in_cv("REST APIs", "Built REST services")


def test_cleaning_raises_the_fit_and_leaves_real_gaps():
    before = lists(["Python", "C"], ["Rust", "Go"], ["open source"])
    after, _ = skills.clean_missing(before, "Skills: Python, C, Go")
    assert after.skills_missing_required == ["Rust"] and after.skills_missing_preferred == ["open source"]
    assert fit_from_skills(before)[0] == 44 and fit_from_skills(after)[0] == 50   # 2 / 4.5, then 2 / max(3.5, 4)


def test_graphql_api_names_are_aliases():
    assert skills.in_cv("GraphQL APIs", "Built GraphQL services") and skills.in_cv("GraphQL", "GraphQL API design")
    assert not skills.in_cv("GraphQL APIs", "Built REST services")
