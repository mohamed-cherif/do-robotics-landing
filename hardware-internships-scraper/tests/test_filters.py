import unittest

from hwintern.filters import Classifier, FilterConfig
from hwintern.models import Job


def job(title, company="Acme", desc="", terms=None, category="", location="Austin, TX", sponsorship=""):
    return Job(source="test", company=company, title=title, url=f"https://x.test/{abs(hash(title))}",
               external_id=str(abs(hash(title))), description=desc, terms=terms or [], category=category,
               location=location, sponsorship=sponsorship, has_full_description=bool(desc))


class ClassifierTests(unittest.TestCase):
    def setUp(self):
        self.clf = Classifier(FilterConfig(exclude_companies=[r"\bUniversity\b"]))

    def accepted(self, j):
        return self.clf.classify(j).accepted

    def test_hardware_intern_with_target_term(self):
        v = self.clf.classify(job("Hardware Engineering Intern - Summer 2027"))
        self.assertTrue(v.accepted)
        self.assertIn("hardware", v.categories)
        self.assertEqual(v.terms, ["Summer 2027"])

    def test_other_term_rejected(self):
        self.assertFalse(self.accepted(job("Electrical Engineer Intern (Summer 2026)")))
        self.assertFalse(self.accepted(job("FPGA Intern - Fall 2026")))
        self.assertFalse(self.accepted(job("ASIC Design Intern - Spring 2027")))

    def test_bare_year(self):
        self.assertTrue(self.accepted(job("2027 Internship - RF Engineering")))
        self.assertFalse(self.accepted(job("2026 Internship - RF Engineering")))

    def test_year_range(self):
        self.assertTrue(self.accepted(job("Embedded Systems Co-op 2026-2027")))

    def test_season_pairs(self):
        self.assertTrue(self.accepted(job("Embedded Intern - Spring/Summer 2027")))
        self.assertFalse(self.accepted(job("Embedded Intern - Fall/Winter 2026")))

    def test_unknown_term_is_flagged_not_rejected(self):
        v = self.clf.classify(job("Embedded Firmware Intern"))
        self.assertTrue(v.accepted)
        self.assertIn("term-unknown", v.flags)

    def test_unknown_term_can_be_rejected(self):
        clf = Classifier(FilterConfig(accept_unknown_term=False))
        self.assertFalse(clf.classify(job("Embedded Firmware Intern")).accepted)

    def test_pure_software_rejected(self):
        self.assertFalse(self.accepted(job("Software Engineer Intern - Summer 2027")))
        self.assertFalse(self.accepted(job("Full Stack Developer Intern")))
        self.assertFalse(self.accepted(job("Machine Learning Intern")))

    def test_software_with_hardware_keyword_accepted(self):
        self.assertTrue(self.accepted(job("Software Engineer Intern - Embedded Systems")))
        self.assertTrue(self.accepted(job("Robotics Software Intern - Manipulation")))
        self.assertTrue(self.accepted(job("Software Developer Intern - Avionics Software")))

    def test_software_with_only_context_words_rejected(self):
        self.assertFalse(self.accepted(job("Software Engineer Intern - Vehicle Software - Summer 2027")))
        self.assertFalse(self.accepted(job("Software Engineer Intern - Aeronautics Systems")))
        self.assertFalse(self.accepted(job("Software Engineer Intern - DV Commodities")))

    def test_acronyms_are_case_sensitive(self):
        self.assertTrue(self.accepted(job("ASIC Intern - Summer 2027")))
        self.assertTrue(self.accepted(job("EE Intern")))
        self.assertFalse(self.accepted(job("Intern - help me ate pd")))

    def test_seniority_and_non_engineering_excluded(self):
        for t in ("Senior Hardware Engineer", "Hardware Engineering Manager", "Electrical Engineer",
                  "Sales Intern - Hardware Division", "Data Trading Analyst Intern", "Technical Consultant Intern"):
            self.assertFalse(self.accepted(job(t)), t)

    def test_not_internship_rejected(self):
        self.assertFalse(self.accepted(job("Hardware Engineer II")))

    def test_coop_and_student_worker(self):
        self.assertTrue(self.accepted(job("Electrical Engineering Co-Op (Summer 2027)")))
        self.assertTrue(self.accepted(job("Student Worker - Firmware Engineer")))

    def test_aggregator_terms_and_category(self):
        self.assertTrue(self.accepted(job("Silicon Engineer Intern/Co-op", terms=["Summer 2027"])))
        self.assertFalse(self.accepted(job("Silicon Engineer Intern/Co-op", terms=["Summer 2026"])))
        # feed says Hardware but the title is generic engineering -> trusted
        self.assertTrue(self.accepted(job("Engineering Intern", terms=["Summer 2027"], category="Hardware")))
        # feed says Hardware but the title is clearly software -> not trusted
        self.assertFalse(self.accepted(job("Software Engineer Intern", terms=["Summer 2027"], category="Hardware")))
        # title names our term even though the feed disagrees
        self.assertTrue(self.accepted(job("PCB Design Intern Summer 2027", terms=["Fall 2026"])))

    def test_description_rescues_ambiguous_title(self):
        desc = "You will design PCB layouts, bring up embedded firmware and debug analog circuits in the lab."
        v = self.clf.classify(job("Engineering Intern", desc=desc))
        self.assertTrue(v.accepted)
        self.assertTrue(any(c.startswith("desc:") for c in v.categories))

    def test_ambiguous_title_without_description_needs_details(self):
        v = self.clf.classify(job("Engineering Intern"))
        self.assertFalse(v.accepted)
        self.assertTrue(v.needs_description)

    def test_flags(self):
        desc = ("Applicants must be a U.S. citizen due to ITAR. Summer 2027. "
                "We are unable to offer visa sponsorship for this role. PhD students preferred.")
        v = self.clf.classify(job("RF Engineer Intern", desc=desc))
        self.assertTrue(v.accepted)
        self.assertIn("citizenship-required", v.flags)
        self.assertIn("no-sponsorship", v.flags)
        self.assertIn("phd", v.flags)

    def test_exclude_flags(self):
        clf = Classifier(FilterConfig(exclude_flags=["citizenship-required"]))
        v = clf.classify(job("RF Engineer Intern", desc="Must be a U.S. citizen. Summer 2027."))
        self.assertFalse(v.accepted)

    def test_location_filters(self):
        clf = Classifier(FilterConfig(location_exclude=[r"India|China"]))
        self.assertFalse(clf.classify(job("Hardware Intern Summer 2027", location="Bangalore, India")).accepted)
        clf = Classifier(FilterConfig(location_include=[r", [A-Z]{2}\b|Remote"]))
        self.assertTrue(clf.classify(job("Hardware Intern Summer 2027", location="Austin, TX")).accepted)
        self.assertFalse(clf.classify(job("Hardware Intern Summer 2027", location="Munich, Germany")).accepted)

    def test_sponsorship_label_exclusion(self):
        clf = Classifier(FilterConfig(exclude_sponsorship=["U.S. Citizenship is Required"]))
        self.assertFalse(clf.classify(job("Hardware Intern", terms=["Summer 2027"],
                                          sponsorship="U.S. Citizenship is Required")).accepted)

    def test_company_exclusion(self):
        self.assertFalse(self.accepted(job("Undergraduate Research Assistant - Materials", company="Some University",
                                           terms=["Summer 2027"], category="Hardware")))

    def test_also_accept_terms(self):
        clf = Classifier(FilterConfig(also_accept_terms=["Spring 2027"]))
        self.assertTrue(clf.classify(job("ASIC Design Intern - Spring 2027")).accepted)


if __name__ == "__main__":
    unittest.main()
