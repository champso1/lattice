#include <catch2/catch_test_macros.hpp>

#include "lattice.hpp"
using namespace lattice;

TEST_CASE("indices are done correctly in multi-dimensional grid", "[main.indices]")
{
	Site site1{3, 6, 7, 1};

	REQUIRE( site1.plus1(2).z == 0 );
	REQUIRE( site1.plus1(0).x == 4 );
	REQUIRE( site1.minus1(0).minus1(0).minus1(0).minus1(0).x == 7 );
}

TEST_CASE("SU(3) generator gives correct matrices", "[main.su3]")
{
	INFO("staring to generate matrices...");
	generate_su3_matrices();
	INFO("finished generating matrices");

	std::vector<Mat3> mats(100);
	std::vector<int> failures{};
	for (size_t i=0; i<100; ++i) {
		Mat3 random_mat = get_random_su3_matrix();
		Mat3 new_mat = random_mat.adjoint()*random_mat;
		mats[i] = new_mat;
		
		if (!new_mat.isIdentity())
			failures.emplace_back(i);
	}

	for (size_t i=0; i<failures.size(); ++i) {
		WARN("matrix " << mats[failures[i]] << " is not the identity");
	}
	
	REQUIRE( failures.size() == 0 );
}
